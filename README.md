# Beyond Vision — Multi-Sensory Campus AI

> **Prototype Status:** Local CPU-oriented **internship research & engineering prototype** (*not a production system or public cloud deployment*). Modality datasets are **independent** and **not synchronized recordings of a single campus**; Sensor telemetry reads historical CSV data rather than live IoT hardware; Lab PPE detection is **experimental and advisory-only**.

Beyond Vision is a multimodal campus intelligence prototype connecting **Audio**, **Video**, **Text**, and **IoT Sensor** pipelines under one authenticated **React + FastAPI** web application to support:
1. **Free-form Question Answering** with source citations and timestamps/page numbers.
2. **Automated Summarization** across spoken recordings, MIT lecture transcripts, and PDF documents.
3. **Cross-Source Reasoning** combining normalized evidence across modalities with explicit sufficiency verdicts, conflict/scope checks, and post-synthesis claim verification.

---

## Table of Contents

1. [Project Overview & Objectives](#1-project-overview--objectives)
2. [System Architecture](#2-system-architecture)
3. [Complete Processing Pipelines](#3-complete-processing-pipelines)
4. [Features by Modality](#4-features-by-modality)
5. [Unified Web Platform Features](#5-unified-web-platform-features)
6. [Technology Stack](#6-technology-stack)
7. [Datasets, Models & Attribution](#7-datasets-models--attribution)
8. [Evaluation Results & Limitations](#8-evaluation-results--limitations)
9. [Installation & Local Setup](#9-installation--local-setup)
10. [Starting Backend & Frontend Locally](#10-starting-backend--frontend-locally)
11. [Local Demo Login & Security Controls](#11-local-demo-login--security-controls)
12. [Screenshot Gallery](#12-screenshot-gallery)
13. [Verified Demonstration Scenarios (S1-S5)](#13-verified-demonstration-scenarios-s1-s5)
14. [Mandatory Disclosures, Limitations & Future Work](#14-mandatory-disclosures-limitations--future-work)
15. [Roadmap History & Acknowledgements](#15-roadmap-history--acknowledgements)

---

## 1. Project Overview & Objectives

Academic and operational campus environments generate heterogeneous signals: spoken lectures and interviews, surveillance or lab safety frames, policy/safety PDFs, and indoor environmental sensor logs. Isolated single-modality tools cannot answer questions that span visual observations, written regulations, spoken context, and environmental measurements.

**Core objectives achieved in this prototype:**
- Preserve and wrap modular modality pipelines inside a unified, authenticated REST API (`backend/app/`) without altering original raw datasets.
- Handle challenging real-world inputs within CPU constraints: humming/noisy speech, blurry/underexposed video frames, and scanned PDFs/images requiring printed OCR.
- Build a grounded **Cross-Modal AI Brain** that normalizes evidence per modality, prevents weak/unrelated retrieval from fabricating confident prose, checks claim grounding post-generation, and explicitly discloses when datasets come from independent dates and locations.
- Integrate a separate experimental **Lab PPE YOLOv11n** model alongside the existing **Sports YOLOv11n** and **MIT Lecture RAG** workflows, pairing PPE observations with retrieved **OSHA 3404** excerpts as informational guidance.

---

## 2. System Architecture

![Beyond Vision — Multi-Sensory Campus AI Architecture](docs/images/beyond_vision_architecture.png)

*Vector version: [docs/images/beyond_vision_architecture.svg](docs/images/beyond_vision_architecture.svg)*

```mermaid
flowchart TB
    UI["React 18 + TypeScript Frontend<br/>Landing · Auth/Demo OTP · 4 Modality Pages · Assistant · Analytics · Settings"]
    Proxy["Vite Dev Proxy (/api/*, /media/*) · HttpOnly bv_session Cookie"]
    GW["FastAPI Backend (backend/app/main.py)<br/>Auth/Rate Limiters · protect_media_mounts (Cache-Control: no-store · HTTP 206)"]

    A["Audio Service<br/>FFmpeg 16 kHz -> 85 Hz HPF + Auto 50/60 Hz Notch<br/>faster-whisper-small int8 + VAD · MiniLM/TF-IDF QA"]
    V["Video & Vision Service<br/>Laplacian/Tenengrad Blur · LAB CLAHE + Unsharp<br/>Sports YOLOv11n · Lab PPE YOLOv11n (Ep15 Exp.) · Lecture FAISS"]
    T["Text & OCR Service<br/>PyMuPDF + CPU RapidOCR (Confirm & Index)<br/>BGE-small-en-v1.5 + FAISS · FLAN-T5-small RAG/Map-Reduce"]
    S["Sensor / IoT Service<br/>Historical UCI Occupancy_Estimation.csv<br/>Threshold Anomalies · Offline RF (occupancy_rf.pkl)"]

    CM["Cross-Modal AI Brain (cross_modal_service.py)<br/>1. Normalized EvidenceItem Retrieval -> 2. Stage A Analysis & Sufficiency<br/>3. Stage B 512-tok Synthesis / Grounded Fallback -> 4. Claim & PPE Overclaim Verification"]

    UI --> Proxy --> GW
    GW --> A & V & T & S
    A & V & T & S --> CM
    CM --> UI
```

---

## 3. Complete Processing Pipelines

### Audio (`backend/app/services/audio_service.py`)
1. **Standardization & Filtering:** Decodes uploaded `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, and `.mp4` streams via **FFmpeg** to `16 kHz` mono 16-bit PCM WAV; applies an `85 Hz` high-pass filter, automatic tonal `50 Hz`/`60 Hz` hum detection & harmonic notch filtering (or manual Off/`50 Hz`/`60 Hz`), optional stationary noise reduction (`noisereduce`), silence trimming, and normalization.
2. **Transcription & Retrieval:** Transcribes with **Faster-Whisper (`small`, CPU `int8`)** and independently toggleable **Silero VAD**, writes structured JSON + timestamped `.txt` transcripts (`[HH:MM:SS]`), extracts 5-minute TF-IDF topic windows, and runs semantic + TF-IDF Q&A (`all-MiniLM-L6-v2` + `AUDIO_DENSE_MIN_SCORE = 0.40`).

### Video & Vision (`backend/app/services/video_service.py`, `vision_enhance_service.py`)
1. **Frame Sampling & Clarity Analysis:** Extracts frames cleanly without modifying uploaded source files; scores sharpness (`Laplacian variance`, `Tenengrad`) and brightness (`L-channel` mean); applies **LAB CLAHE** and conservative unsharp masking (`auto`/`on`/`off`) when blurry/dark; flags severe blur warnings (`Laplacian variance < 30` / threshold).
2. **Dual Independent Object Detectors:**
   - **Sports YOLOv11n (`best.pt`, tracked default):** Detects `person`, `skateboard`, `sports_ball`.
   - **Lab PPE YOLOv11n (Experimental Epoch 15 `best.pt`, local-only / untracked, explicit selection):** Defaults to `enhance_mode="off"`, `conf=0.25`; separates raw boxes from an **Advisory PPE Assessment** (`Detected PPE`, `Possible PPE Concern`, `Uncertain / Insufficient Evidence`) that suppresses contradictory positive/negative pairs (e.g., `Gloves` + `No Gloves`) to `Uncertain` and links informational **OSHA 3404** excerpts via Text RAG. Requires the untracked local PPE assets to be supplied.
3. **Lecture Video RAG:** Retrieves across pre-transcribed **MIT 6.0001** lecture chunks using FAISS (`all-MiniLM-L6-v2`, cutoff `0.37`) with TF-IDF fallback (`0.18`).

### Text & Printed OCR (`backend/app/services/text_service.py`, `ocr_service.py`)
1. **Native Extraction + Printed OCR Review:** Uses **PyMuPDF** for selectable PDF pages (`>= 50` chars) and CPU **RapidOCR ONNX** (`rapidocr-onnxruntime`) for scanned PDF pages or `.png`/`.jpg`/`.jpeg` uploads (reusing Phase 2 deskew/blur/CLAHE preprocessing). Extracted OCR pages open in an **editable review step** with page-level confidence warnings (`< 0.65`) prior to explicit **Confirm & Index**.
2. **Embeddings, FAISS & RAG Synthesis:** Chunks prose cleanly, embeds with **`BAAI/bge-small-en-v1.5` (`384`-d)** into FAISS (`201` base chunks + runtime JSON overlay), and runs **`google/flan-t5-small`** for grounded Q&A, hierarchical Map-Reduce summarization, and cross-document comparison.

### Sensor / IoT (`backend/app/services/sensor_service.py`)
- Reads historical **UCI Room Occupancy (`Occupancy_Estimation.csv`, `10,129` rows)** or validated CSV/Excel uploads (`Temperature`, `Light`, `Sound`, `S5_CO2`, `S5_CO2_Slope`, `S6_PIR`/`S7_PIR`), flags threshold anomalies (`CO2 > 800 ppm`, `CO2 Slope > 2.0`, `Sound > 1.5`, `Temp > 27.5 °C`), evaluates chronological `80/20` splits (`2,026` test rows), and executes manual or preset (`Empty room (night)`, `Lecture in progress`, `Just left`) predictions via trained Random Forest models (`occupancy_rf.pkl`).

### Cross-Modal AI Brain (`backend/app/services/cross_modal_service.py`)
1. **Modality-Focused Subqueries & Normalized `EvidenceItem`s:** Retrieves independently from Audio, Video (Lecture FAISS + stored YOLO Sports/PPE records), Text (`TEXT_DENSE_MIN_SCORE = 0.65`), and Sensor (strict environmental/occupancy query gate so generic terms do not false-fire), keeping original score scales separate.
2. **Stage A — Deterministic Evidence Analysis:** Assigns per-item `direct`/`indirect`/`weak` strength, response-level `sufficient`/`partial`/`insufficient` verdicts, concept-aligned vs. distinct-topic checks, `Person`/`person` Video-vs-Sensor discrepancy checks, PPE advisory `observation_note`s, and unsynchronized scope disclosures.
3. **Stage B — Budgeted Synthesis & Claim Grounding:** Enforces a `400`-token evidence budget within FLAN-T5-small's `512`-token limit, prefers a grounded deterministic synthesis fallback whenever FLAN-T5 output is empty, repetitive, or broken, verifies every synthesized claim against full-text evidence (blocking negation flips and PPE compliance overclaims), and attaches exact verifiable citations.

---

## 4. Features by Modality

| Modality | Core Capabilities | Key Limits / Prototype Boundaries |
| :--- | :--- | :--- |
| **Audio** | Recording inspection, authenticated raw/processed WAV comparison playback, configurable HPF + auto `50/60 Hz` hum + Denoise/VAD preprocessing, Faster-Whisper transcription, timestamped Q&A, live WER runner, TXT/JSON export | `0–90 s` WER verified on `Interview_Audio` & `Presentation_Audio`; noisy `Presentation_Audio` regressed with auto VAD+denoise; no speaker diarization |
| **Video** | Upload MP4/AVI/MOV/JPG/PNG, frame sampling, blur/brightness scoring & LAB CLAHE comparison, Sports YOLOv11n & experimental Lab PPE YOLOv11n inference, OSHA linkage, MIT Lecture transcript Q&A | Experimental PPE stopped cleanly at Epoch 15/16 (`No Gloves` has `0` unseen targets); severe blur limits semantic recovery |
| **Text** | Library browser (`5` core documents), printed OCR extract/edit/confirm workflow, single-doc & cross-doc Q&A, Map-Reduce summaries (`summary`, `study_notes`, `key_points`), clickable page citations | Printed/scanned OCR only; handwritten recognition (`TrOCR`) was evaluated on CPU and deferred |
| **Sensor/IoT** | Multi-feature historical telemetry charts, hourly occupancy profile, threshold anomaly summaries, manual & preset Random Forest predictor (`Occupied`/`Empty` + `0–3` people probabilities) | Reads offline CSV logs (`2017-12-22` to `2018-01-11`) — **no live hardware**; **Live Sensor Replay** remains unimplemented |

---

## 5. Unified Web Platform Features

- **Unified Overview (`/dashboard`):** Live counts across all 4 modalities, Sports & Experimental PPE model summary cards, `8`-model inventory, settings isolation disclosure, and recent activity feed (`GET /api/overview`).
- **4-Modality Global Search (`Layout.tsx` + `GET /api/search`):** Searches Audio transcripts (`Transcript`), MIT Lecture transcripts (`Transcript`), stored Sports/PPE YOLO analyses (`Video Detection`), indexed PDFs (`Indexed Document`), and historical UCI Sensor stats/anomalies (`Dataset Statistic`), filtering out noise and displaying an unsynchronized provenance footer.
- **Cross-Modal AI Assistant (`/dashboard/assistant`):** Modality selector toggles, 6 suggested prompts (including **`Lab PPE + OSHA`**), `Direct/Sufficient` vs. `Partial` vs. `Insufficient` status pills, collapsible `EvidenceItem` cards, claim-level grounding breakdown (`Supported` / `Partial` / `Unsupported`), and cross-source relationship notes.
- **Analytics & Reports (`/dashboard/analytics`):** Cross-modality benchmark chart plus dedicated module panels and a **Sequence-Disjoint Lab PPE Report** contrasting Training Log (`results.csv`), Validation (`Sequence 019`), and Held-Out Test (`Sequence 001`) alongside per-class metrics (`No Gloves` highlighted with `0 unseen targets`).
- **Authentication & Media Protection (`auth_service.py`, `main.py`):** Signed `HttpOnly` `bv_session` cookies, `bcrypt` password verification, sliding-window rate limiters, 3-stage Demo OTP password recovery, and `/media/*` middleware enforcing auth checks + `Cache-Control: no-store` while preserving HTTP `206 Partial Content` byte-range seeking.
- **Settings (`/dashboard/settings`):** Dark/Light theme switcher plus saved preference controls (`whisper_model`, `yolo_confidence`, `video_frame_interval_s`, `text_top_k`) accompanied by a **Local Preference Storage Notice (Prototype Boundary)** clarifying that saved preferences are persisted locally and not connected to active inference defaults.

---

## 6. Technology Stack

### Frontend (`BeyondVision_Frontend/package.json`)
| Package | Version | Purpose |
| :--- | :--- | :--- |
| `react` / `react-dom` | `^18.3.1` | Component UI & route-based lazy rendering |
| `typescript` | `~5.6.2` | Strict static typing |
| `vite` / `@tailwindcss/vite` | `^6.0.5` / `^4.0.0` | Dev server (`/api` & `/media` proxy), Tailwind CSS v4 styling |
| `react-router-dom` | `^6.28.1` | Protected client routing |
| `recharts` | `^2.15.0` | Telemetry, WER, Training & Benchmark visualizations |
| `framer-motion` / `lucide-react` | `^11.15.0` / `^0.468.0` | UI transitions & iconography |

### Backend & AI/ML (`backend/requirements.txt`)
| Component | Requirement | Role |
| :--- | :--- | :--- |
| Web API & Security | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `pydantic>=2.0.0`, `bcrypt>=4.1.0` | REST endpoints, static media guard, password/session security |
| Audio DSP & ASR | `faster-whisper>=1.0.3`, `librosa>=0.10.2`, `soundfile>=0.12.1`, `noisereduce>=3.0.0`, `scipy>=1.13.0`, `FFmpeg` (CLI) | `16 kHz` preprocessing, auto `50/60 Hz` hum attenuation, CPU `int8` transcription |
| Vision & Detection | `ultralytics>=8.4.0`, `opencv-python>=4.10.0` | Blur/exposure scoring, LAB CLAHE, unsharp masking, Sports & PPE `YOLOv11n` |
| Text RAG & OCR | `pymupdf>=1.24.0`, `rapidocr-onnxruntime>=1.2.3`, `faiss-cpu>=1.8.0`, `sentence-transformers>=3.0.0`, `transformers>=4.45.0`, `accelerate>=0.34.0`, `python-docx>=1.1.0` | Native/OCR text extraction, `BGE-small-en-v1.5` embeddings, FAISS, `FLAN-T5-small`, `all-MiniLM-L6-v2` |
| Sensor Analytics | `numpy>=1.26.0`, `pandas>=2.0.0`, `scikit-learn>=1.4.0`, `joblib>=1.3.0`, `openpyxl>=3.1.0` | Historical CSV feature engineering & Random Forest occupancy prediction |

---

## 7. Datasets, Models & Attribution

> **Licensing & Repository Contents Notice:** This repository does **not** include a root `LICENSE` file; do not assume a single repository-wide permissive open-source license. Upstream datasets and pretrained models retain their respective original licenses/terms documented below. Furthermore, **datasets across modalities were collected independently and are not synchronized recordings from the same campus.**
>
> **Tracked GitHub Assets vs. Local-Only / Untracked Assets:** Root-level dataset folders (`Audio_Dataset/`, `Document_Dataset/`, `Images_Dataset/`, `Sensor_Dataset/`, `Video_Dataset/`), the prepared PPE dataset (`BeyondVision_video_trained/ppe_dataset/`), the experimental Lab PPE runs/weights (`BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/` and `ppe_ablation_phase64/`), and `IoT sensor/models/` are **untracked / local-only** and are **not** included in GitHub. Where module-level processed data, indexes, or Sports weights are tracked in GitHub, their exact repository paths are listed below.

| Modality | Tracked Repository Assets (GitHub) | Local-Only / Untracked Assets (Not in GitHub) | Verified Source / Licensing Info | Models Used |
| :--- | :--- | :--- | :--- | :--- |
| **Audio** | `BeyondVision_Audio_Module/Audio_Dataset/` (`Interview_Audio.wav`, `ES2008a.Mix-Headset.wav`, `Presentation_Audio.wav`); processed `16 kHz` WAVs, `.txt`/`.json` transcripts, and `.json` summaries for all `4` recordings (including `Banking_Conversation`) in `BeyondVision_Audio_Module/processed/` | Root `Audio_Dataset/` (and source `Banking_Conversation.WAV`, `149.69 MB`, omitted due to GitHub's `100 MiB` limit) | AMI Meeting Corpus (`ES2008a`) & team sample recordings; no standalone license file in dataset | `Systran/faster-whisper-small` (`int8` + Silero VAD), `sentence-transformers/all-MiniLM-L6-v2`, TF-IDF (cached/downloaded on setup) |
| **Video (Sports)** | `BeyondVision_video_trained/dataset/` (`48` images: `person`, `skateboard`, `sports_ball`) and `BeyondVision_video_trained/runs/detect/BeyondVision/sports_detection/weights/best.pt` (+ `last.pt`, `results.csv`, plots) | Uploaded user test videos/frames under runtime storage | Roboflow export (`Beyond Vision Sports Detection - v1`); no license field specified in local `data.yaml` | Custom fine-tuned **YOLOv11n** (`sports_detection/weights/best.pt`, tracked) |
| **Video (Lab PPE)** | *None — experimental Lab PPE weights, dataset, and evaluation outputs are not stored in GitHub* | Root `Images_Dataset/`, prepared sequence-disjoint `BeyondVision_video_trained/ppe_dataset/` (`251` images / `1,741` boxes -> `177` Train `005/018/626471`, `45` Val `019`, `29` Test `001`), `BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/` (`weights/best.pt` Ep 15 of 30, `results.csv`, `ppe_evaluation_report.json`, plots), `ppe_ablation_phase64/`, `train_ppe.py`, `evaluate_ppe.py` | `Images_Dataset/data.yaml` (`prisha-shiwankar/lab-ppe-dtnkl/1`): **CC BY 4.0** | Experimental **YOLOv11n** (`ppe_detection/weights/best.pt`, local-only / untracked) |
| **Video (Lectures)** | `BeyondVision_video_trained/lecture_system/` (`transcripts/`, `chunks/`, `summaries/` for MIT 6.0001 Lectures 1–3, plus `vector_db/lectures.index`, `embeddings.npy`, `metadata.json`) | Root `Video_Dataset/` (raw source `.mp4` lecture videos) | MIT OpenCourseWare (`6.0001`) course video lectures | `sentence-transformers/all-MiniLM-L6-v2` + FAISS (`lectures.index`) |
| **Text** | `BeyondVision_Text_Trained/04_Outputs/Text_Module/` (`extracted_text/`, `cleaned_text/`, `chunks/all_chunks.json` with `201` chunks) and `BeyondVision_Text_Trained/03_Models/Text_Module/faiss_index/` (`beyond_vision.faiss`, `chunk_embeddings.npy`, `chunks_metadata.json`, `embedding_manifest.json`) | Root `Document_Dataset/` (raw source PDFs: MIT 6.0001 Lectures 1–3 [`70`+ pages], `OSHA 3404` [`52` pages], `CDC HEADS UP` [`4` pages]) | MIT OCW Creative Commons course slides; U.S. government `OSHA 3404` & `CDC HEADS UP` guides | `BAAI/bge-small-en-v1.5` (`384`-d) + FAISS + `google/flan-t5-small` + `RapidOCR` |
| **Sensor/IoT** | `IoT sensor/Occupancy_Estimation.csv` (`10,129` readings, `2017-12-22` to `2018-01-11`) and `IoT sensor/train_occupancy.py` | Root `Sensor_Dataset/` and trained RF model `IoT sensor/models/occupancy_rf.pkl` (generated locally via `train_occupancy.py`) | UCI Room Occupancy Estimation dataset | Custom Random Forest (`IoT sensor/models/occupancy_rf.pkl`, generated locally) |

---

## 8. Evaluation Results & Limitations

### Automated Integration & Scenario Suite (Completed Local Snapshot)
- **`python -m unittest discover -s tests -v`:** **`32 / 32` tests passing** (`226.700 s` on CPU; verified on the completed local project snapshot covering `test_api.py` [24], `test_milestone_7_2.py` [3], and `test_milestone_7_3.py` [5 scenarios `S1`–`S5`]).
- **Frontend Production Build:** `tsc -b && vite build` passes cleanly (`0` errors; verified on the completed local snapshot after the final `SettingsPage.tsx` edit).
- **Fresh-Clone Scope Caveat:** These verification runs reflect the completed local project environment (where untracked local PPE weights/dataset, `ppe_detection/` evaluation reports, `occupancy_rf.pkl`, and cached Hugging Face weights were present) and do **not** guarantee that all optional, untracked model and dataset assets exist automatically in a fresh clone.

### Modality Benchmarks (Verified Reports Only)

| Module / Benchmark | Scope & Split | Measured Results | Key Limitations / Caveats |
| :--- | :--- | :--- | :--- |
| **Audio ASR** (`evaluate_phase1_audio.py`) | `0–90 s` windows, CPU `int8` (`Interview`: `233` words; `Presentation`: `277` words) | Clean baseline WER: `6.87%` (`Interview`, `179.9 s`) / `23.10%` (`Pres.`, `91.6 s`). Clean `auto` HPF+VAD: `6.44%` (`118.85 s`) / `22.38%` (`106.53 s`). `50 Hz` hum suppressed by `80.7 dB` / `76.0 dB` | Noisy `Presentation_Audio` regressed from `37.55%` to `42.24%` WER under `auto + light` denoising/VAD (`AudioPage` keeps VAD & denoise independently toggleable) |
| **Video — Sports YOLO** (`sports_detection/results.csv`) | `20` epochs on `Beyond Vision Sports Detection - v1` (`48` images total) | `mAP@50 = 67.40%`, `Precision = 78.79%`, `Recall = 65.04%`, `mAP@50-95 = 47.61%` | Small dataset; blur ablation (`phase2_eval_report.json`, `4` images) shows `Gaussian k7` matched recall drops `1.0 -> 0.75` (raw) / `0.6875` (`auto` enhanced) — sharpening cannot restore severe blur loss |
| **Video — Lab PPE Training** (`ppe_detection/results.csv`) | Training loop stopped cleanly at Epoch `16/30`; `best.pt` saved from Epoch `15` | Training CSV last-epoch in-loop Val `mAP@50 = 84.60%` (`P=81.9%`, `R=76.5%`, total training `4156.22 s`) | Training CSV metrics reflect in-loop training tracking and must be read separately from unseen split evaluations |
| **Video — Lab PPE Validation** (`ppe_evaluation_report.json`) | Unseen **Validation (`seq 019`, `45` images, `9/10` classes)** | `Precision = 72.31%`, `Recall = 83.90%`, `mAP@50 = 83.73%`, `mAP@50-95 = 52.33%` (`154.38 ms/img` CPU) | **`No Gloves` has `0` validation targets (`N/A`)**; `No Lab Coat` precision `39.3%`; `Glasses` precision `20.8%` |
| **Video — Lab PPE Held-Out Test** (`ppe_evaluation_report.json`) | Unseen **Held-Out Test (`seq 001`, `29` images, `9/10` classes)** | `Precision = 74.76%`, `Recall = 72.09%`, `mAP@50 = 80.49%`, `mAP@50-95 = 53.71%` (`161.71 ms/img` CPU); small `<32² px` recall `77.5%` (`31/40`) vs large `90.0%` (`54/60`) | **`No Gloves` has `0` unseen test targets (`N/A`)**; weak violation classes: **`No Mask`** (`6` boxes, Recall `16.2%`, `mAP50 = 32.8%`) and **`No Glasses`** (`3` boxes, `mAP50 = 53.7%`); training seq `626471_707..729` contains bench-item labeling ambiguity |
| **Text RAG** (`evaluation_report.md`) | `22` cases over `201` chunks (`BAAI/bge-small-en-v1.5` + `flan-t5-small`) | Q&A (`10`): `Recall@5 = 1.0`, `Faithfulness = 1.0`, `Cite Acc = 1.0`, `8.136 s` avg; Neg. Control (`2`): `Refusal = 1.0`; Summary (`5`): `Coverage = 0.933`, `41.916 s` avg; Cross-Doc (`5`): `Multi-Doc Recall = 1.0`, `19.175 s` avg | Summarization & Cross-Doc generation have `19–42 s` CPU latency; OCR covers **printed/scanned** documents (`TrOCR` handwriting deferred) |
| **Sensor RF** (`sensor_service.py`) | Chronological final `20%` test split (`2,026` of `10,129` rows) | Binary occupancy `Accuracy = 98.32%` (`Precision_occupied = 100.0%`, `Recall_occupied = 87.64%`), `People Count Accuracy = 93.34%` | Historical dataset (`2017-12-22` to `2018-01-11`), not live hardware |

---

## 9. Installation & Local Setup

### Prerequisites
- **Python `3.11 – 3.13`** and **Node.js `18+`** (`npm`)
- **FFmpeg** installed and available on `PATH` (verify with `ffmpeg -version`)
- **Git** and local model/dataset prerequisites (or internet access on first run to cache Hugging Face models `BAAI/bge-small-en-v1.5`, `google/flan-t5-small`, `sentence-transformers/all-MiniLM-L6-v2`, `Systran/faster-whisper-small`)

### 1. Backend Virtual Environment & Dependencies
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Sensor Random Forest Model (If Not Yet Generated Locally)
```powershell
python "..\IoT sensor\train_occupancy.py" "..\IoT sensor\Occupancy_Estimation.csv"
```
*Verifies/creates `IoT sensor/models/occupancy_rf.pkl`.*

### 3. Environment Configuration (Optional)
Copy `backend/.env.example` to `backend/.env` if overriding defaults (the backend defaults to `127.0.0.1:8000`, CORS for `localhost:5173`/`127.0.0.1:5173`, and local `DEMO_OTP_MODE=true`). Never commit `.env` or runtime secrets.

### 4. Frontend Dependencies
```powershell
cd ..\BeyondVision_Frontend
npm install
```

### 5. Tracked Checkpoints vs. Separately Supplied Local PPE Assets
- **Included in GitHub:** Sports YOLOv11n checkpoint (`BeyondVision_video_trained/runs/detect/BeyondVision/sports_detection/weights/best.pt`), MIT lecture FAISS index (`BeyondVision_video_trained/lecture_system/vector_db/lectures.index`), and Text base FAISS index (`BeyondVision_Text_Trained/03_Models/Text_Module/faiss_index/`) are tracked in the repository.
- **Not Included in GitHub (Required Separately for Lab PPE & Scenario S1):** The experimental Lab PPE Epoch 15 checkpoint (`BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/weights/best.pt`), prepared `BeyondVision_video_trained/ppe_dataset/` (`74` valid/test images), and local PPE evaluation artifacts (`results.csv`, `ppe_evaluation_report.json`, SVG/JPG plots under `ppe_detection/` and `ppe_ablation_phase64/`) are **untracked / local-only**. A fresh GitHub clone cannot run the **Lab PPE YOLOv11n** detector, view Lab PPE evaluation plots/tables, or execute Scenario **S1 (`Lab PPE + OSHA`)** until those local PPE assets are separately supplied.

---

## 10. Starting Backend & Frontend Locally

**Terminal 1 — FastAPI Backend (`127.0.0.1:8000`):**
```powershell
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Wait for `Text Intelligence FAISS + models pre-warmed.` and `Application startup complete.` before running interactive browser queries (~15–35 s on first cold load on CPU). Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

**Terminal 2 — React + Vite Frontend (`127.0.0.1:5173`):**
```powershell
cd BeyondVision_Frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
Open **`http://127.0.0.1:5173`** (Vite proxies `/api/*` and `/media/*` to `http://127.0.0.1:8000`).

---

## 11. Local Demo Login & Security Controls

- **Local Demo Account (Local Development Only — Do Not Use in Production):**
  - **Account:** Email `demo@beyondvision.ai` / Username `beyondvision` *(verified against a salted `bcrypt` hash; never intended as a production credential)*
  - **Password:** Supplied separately for the local demonstration *(omitted from this public README)*
- **Demo Password Reset Flow:** `/forgot-password` demonstrates a local-only 3-stage CSPRNG 6-digit OTP challenge (`5`-minute expiry, `5` attempts max, sliding-window rate limits, session `token_version` invalidation). In `DEMO_OTP_MODE=true`, the generated code is displayed in a UI banner explicitly stating that **no actual email was sent**.
- **Protected Media Mounts:** `/media/*` assets require a valid `bv_session` cookie (or Bearer token), return `Cache-Control: no-store` so browser-cached media does not remain reusable after logout, and preserve HTTP `206 Partial Content` range seeking.

---

## 12. Screenshot Gallery

*All screenshots below are genuine captures of the running local application under `docs/images/` (Desktop captured at `1024×640` with full navigation sidebar; Mobile captured at `375×812`).*

### Unified Overview, Global Search & Settings
| Overview Dashboard (`1024×640`) | Settings Prototype Boundary Notice (`1024×640`) | Mobile Global Search (`375×812`) |
| :---: | :---: | :---: |
| ![Overview Dashboard](docs/images/01_overview_desktop.png) | ![Settings Page](docs/images/08_settings_prototype_notice_desktop.png) | ![Mobile Global Search](docs/images/09_global_search_mobile.png) |

### Modality Modules (Audio, Video PPE + OSHA, Text & Sensor)
| Audio Q&A & WER (`1024×640`) | Text Q&A & OSHA Page Citations (`1024×640`) | Sensor UCI Stats & RF Predictor (`1024×640`) |
| :---: | :---: | :---: |
| ![Audio Q&A and WER](docs/images/02_audio_qa_wer_desktop.png) | ![Text Q&A Citations](docs/images/04_text_rag_citations_desktop.png) | ![Sensor Prediction](docs/images/05_sensor_historical_prediction_desktop.png) |

### Video Lab PPE (Experimental Epoch 15) & OSHA Reference Flow
| Sports vs. PPE Selector & Disjoint Gallery | Advisory PPE Assessment vs. Raw Detections | Annotated Frame & Blur Metric | Blur Warning & OSHA 3404 Excerpts |
| :---: | :---: | :---: | :---: |
| ![PPE Selector & Gallery](docs/images/03a_video_ppe_models_gallery_desktop.png) | ![Advisory PPE Assessment](docs/images/03b_video_ppe_assessment_desktop.png) | ![Annotated Frame](docs/images/03c_video_ppe_frame_desktop.png) | ![OSHA Guidance](docs/images/03d_video_ppe_osha_desktop.png) |

### Cross-Modal AI Assistant & Analytics
| Assistant Grounded Synthesis (`1024×640`) | Normalized Evidence Cards (`1024×640`) | Claim-Level Grounding (`1024×640`) | Mobile Assistant Guard (`375×812`) |
| :---: | :---: | :---: | :---: |
| ![Assistant Answer](docs/images/06a_assistant_answer_desktop.png) | ![Assistant Evidence Cards](docs/images/06b_assistant_evidence_desktop.png) | ![Claim Grounding](docs/images/06c_assistant_grounding_desktop.png) | ![Mobile Assistant](docs/images/10_assistant_mobile.png) |

| Cross-Modality Benchmark Chart | Lab PPE Training vs. Val vs. Test Splits | Per-Class PPE Table & `No Gloves` Limits |
| :---: | :---: | :---: |
| ![Analytics Benchmarks](docs/images/07a_analytics_benchmarks_desktop.png) | ![Analytics PPE Splits](docs/images/07b_analytics_ppe_splits_desktop.png) | ![Analytics PPE Limitations](docs/images/07c_analytics_ppe_limitations_desktop.png) |

---

## 13. Verified Demonstration Scenarios (S1-S5)

> **Fresh-Clone & Runtime Prerequisites Before Running S1–S5:**
> - **Lab PPE Assets (Required for `S1` & Lab PPE Video Mode):** Because `BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/` (`weights/best.pt` and evaluation artifacts) and `BeyondVision_video_trained/ppe_dataset/` are **not included in GitHub**, a fresh clone cannot run the Lab PPE detector or **Scenario S1 (`Lab PPE + OSHA`)** until those local assets are separately supplied.
> - **Initial Local Video/Image Analysis (Required for `S1` & Global Search `Video Detection`):** `backend/runtime/` (`video_analyses.json`) starts empty on a fresh clone. You must first run at least one image or video analysis on `/dashboard/video` so stored detection records exist locally for **Cross-Modal AI (`S1`)** and **Global Search `Video Detection` (`S5`)** to retrieve.
> - **Other Local Setup Prerequisites:** Run `IoT sensor/train_occupancy.py` to generate `occupancy_rf.pkl` (`S3`), ensure `FFmpeg` is on `PATH`, obtain the local demo password separately, and allow initial download/caching of Hugging Face & RapidOCR models.

See [backend/README.md — Section 7 Local Demonstration Runbook](backend/README.md#7-local-demonstration-runbook-prototype) for full startup checks and step-by-step presenter guidance. All five scenarios below were verified on the completed local project snapshot via automated end-to-end tests (`backend/tests/test_milestone_7_3.py`):

- **S1 — Lab PPE + OSHA (`Video` + `Text`):** First analyze a prepared `valid/` or `test/` PPE image in `/dashboard/video` under **Lab PPE YOLOv11n**; then on `/dashboard/assistant` click the **`Lab PPE + OSHA`** chip:
  > *"Compare stored Lab PPE YOLO observations (gloves, lab coat, glasses, mask, shoes) with referenced OSHA 3404 laboratory safety guidance."*
  - **Expected:** Advisory PPE status separated from `OSHA 3404 Laboratory Safety Guidance` (`p.<N>`) citations, explicit `Epoch 15`, `No Gloves` unseen-target, `Shoes`, and `Mask` caveats, plus unsynchronized provenance disclosure.
- **S2 — Audio + Text (`Audio` + `Text`):**
  > *"Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance."*
  - **Expected:** Spoken timestamps from `Presentation_Audio [HH:MM:SS - HH:MM:SS]` alongside `OSHA 3404` page locators, explicitly marked as distinct topics from separate, unsynchronized sources.
- **S3 — Sensor + Text (`Sensor` + `Text`):**
  > *"Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 laboratory safety guidance."*
  - **Expected:** Historical `Occupancy_Estimation.csv` summaries (`2017-12-22 to 2018-01-11`, peak CO2 `1270.0 ppm`) + `OSHA 3404` page citations, explicitly labeled as historical environmental logs rather than live campus hardware.
- **S4 — Insufficient & Contradictory Evidence Guards (`All Modalities`):**
  > *"How do you bake a chocolate souffle on Mars permafrost?"*
  - **Expected:** `Insufficient` verdict badge, `0` evidence items, and `0` fabricated claims. Similarly, pairing a `0`-person YOLO clip with occupied UCI sensor logs yields an explicit unsynchronized scope note rather than claiming a confirmed same-room contradiction.
- **S5 — Unified Application Walkthrough:** Demonstrates Overview counts, Global Search across all four source types (`CO2`, `OSHA`, `Excel`, `python`, noise filter `zxqvknonsense991`), Analytics splits, Settings boundary notice, protected `/media/*` playback, and Logout session invalidation.

---

## 14. Mandatory Disclosures, Limitations & Future Work

### Explicit Prototype Disclosures
1. **Independent, Unsynchronized Datasets:** Audio, Video, Text, and Sensor datasets originate from separate projects, rooms, and years (e.g., UCI logs from `2017–2018`, MIT 6.0001 lectures, Roboflow exports, OSHA/CDC PDFs). Beyond Vision never treats retrieved signals as simultaneous live observations of a single facility.
2. **Experimental Advisory PPE Detection:** Lab PPE YOLOv11n (`Epoch 15`, local-only / untracked in GitHub) is an experimental prototype, **not** a certified workplace safety compliance system:
   - **`No Gloves` has `0` targets in both unseen Validation (`019`) and Held-Out Test (`001`) splits** (`N/A` unseen metrics).
   - Violation classes **`No Mask`** (`Test mAP50 = 32.8%`, `Recall = 16.2%`, `6` boxes) and **`No Glasses`** (`Test mAP50 = 53.7%`, `3` boxes) have small unseen evaluation counts.
   - **`Shoes` detection confirms shoe presence only** (never chemical resistance or closed-toe lab compliance); **`Mask` detection confirms face covering presence only** (never N95/respirator fit or compliance).
3. **Historical Sensor Data & Deferred Replay:** Sensor analytics and predictions run exclusively on `Occupancy_Estimation.csv` and uploaded CSV/Excel files — **no live IoT hardware is connected**. **Live Sensor Replay** remains unimplemented.
4. **Printed OCR Only (Handwriting Deferred):** Printed/scanned PDF & image OCR via `RapidOCR` requires user review before FAISS indexing; CPU `microsoft/trocr-small-handwritten` handwriting recognition was benchmarked for feasibility and deferred.
5. **CPU Execution Latency:** Running Faster-Whisper (`int8`), YOLOv11n, `RapidOCR`, `BGE-small`, and `FLAN-T5-small` sequentially on CPU incurs noticeable inference time (`~4–22 s` for RAG/Cross-Modal Q&A, `~19–42 s` for Cross-Doc/Map-Reduce summarization, `~155–162 ms/img` for PPE YOLO, and `~100+ s` on longer audio transcriptions).
6. **Settings Isolation & Local State:** `SettingsPage` fields (`whisper_model`, `yolo_confidence`, `video_frame_interval_s`, `text_top_k`) persist to local runtime JSON only and are **not wired** to override inference defaults. User accounts and OTP challenges use local JSON files intended solely for offline demo use (must be replaced with a database, TLS, and SMTP delivery before any production deployment).

### Future Work
- Expand sequence-disjoint PPE training/evaluation sequences with sufficient unseen `No Gloves`, `No Mask`, and `No Glasses` examples before re-training.
- Implement **Live Sensor Replay** streaming over historical telemetry windows as a controlled demonstration mode.
- Wire configurable Settings parameters safely into per-pipeline runtime overrides if user-customizable inference tuning is desired.
- Replace JSON auth/OTP persistence and CPU-only sequential inference with database-backed auth and GPU/vLLM acceleration when moving beyond prototype stage.

---

## 15. Roadmap History & Acknowledgements

### Original Roadmap Progress vs. Actual Implementation Sequence

| Milestone / Phase | Implementation Summary | Status |
| :--- | :--- | :--- |
| **Phases 1–4** *(Original Phases 1–4: Audio, Video Clarity, Printed OCR, Security/A11y)* | Audio DSP + auto `50/60 Hz` hum + Faster-Whisper CPU `int8`; Video blur/exposure + LAB CLAHE + unsharp masking; `RapidOCR` editable PDF/image indexing; auth, OTP, rate limiting & `/media/*` guards | Completed & merged (`main` `1a8d58b`) |
| **Original Phase 5** *(Live Sensor Replay)* | Planned streaming replay over historical UCI sensor windows (Sensor/IoT work remained on hold) | **Deferred / not implemented** |
| **Actual Phase 5** *(Cross-Modal AI Brain, Milestones 5.1–5.5; substantially covers **Original Phase 7**)* | Normalized `EvidenceItem`, calibrated thresholds, two-stage FLAN-T5 + deterministic fallback synthesis, polarity/overclaim grounding guards & Assistant UI (fulfills Original Phase 7 AI Brain objectives) | Completed & merged (`origin/main` PR #4) |
| **Original Phase 6** *(Lab PPE Detection, Phases 6.1–6.5)* | Sequence-disjoint PPE dataset (`251` imgs), Ep15 experimental training & ablation, advisory UI + OSHA RAG citations (weights/dataset retained locally, untracked in GitHub) | Completed as experimental prototype (`origin/main` PR #5) |
| **Original Phase 8** *(Complete Integration & Testing, Milestones 7.1–7.3)* | Cross-Modal PPE safety integration, Overview/Analytics PPE splits, 4-modality Global Search, `/media/*` `no-store`, `test_milestone_7_2.py`, `test_milestone_7_3.py` (`32/32` OK locally), demo runbook & Settings notice | Completed & merged (`origin/main` `3120b1a` PR #6) |
| **Original Phase 9** *(Final Demo & Documentation, Milestones 9.1–9.3+)* | Milestone 9.1 demo audit, Milestone 9.2 architecture diagram & 17 UI screenshots (`docs/images/`), Milestone 9.3 root `README.md` | In progress (`README.md` drafted on `main`) |

### Acknowledgements
- **Open-Source Frameworks & Pretrained Models:** FastAPI, React, Vite, Tailwind CSS, Recharts, Ultralytics (`YOLOv11n`), `SYSTRAN/faster-whisper`, Hugging Face Transformers (`google/flan-t5-small`), `BAAI/bge-small-en-v1.5`, `sentence-transformers/all-MiniLM-L6-v2`, Meta `FAISS`, `RapidOCR`, and `scikit-learn`.
- **Datasets & Reference Material:** Lab PPE dataset (`prisha-shiwankar/lab-ppe-dtnkl/1`, CC BY 4.0 via Roboflow), Roboflow Sports detection export, AMI Meeting Corpus (`ES2008a`), MIT OpenCourseWare `6.0001`, U.S. OSHA `3404` & CDC `HEADS UP` safety guides, and UCI Room Occupancy Estimation dataset.

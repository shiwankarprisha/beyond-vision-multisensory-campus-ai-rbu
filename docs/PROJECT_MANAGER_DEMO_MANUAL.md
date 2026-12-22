# Beyond Vision — Project Manager Demonstration Manual

> **Prototype Scope Notice:** Beyond Vision is a local, CPU-oriented **internship research and engineering prototype** — not a production service or public cloud deployment. Every dataset across **Audio**, **Video**, **Text**, and **Sensor/IoT** originates from an independent source and time period (they are **not** synchronized recordings of a single campus room). **Sensor Intelligence** reads historical CSV logs (`Occupancy_Estimation.csv`, `2017-12-22` to `2018-01-11`) rather than live IoT hardware, and **Lab PPE YOLOv11n** is an experimental, **advisory-only** visual detector.

---

## Table of Contents

1. [Prerequisites & Local Startup Instructions](#1-prerequisites--local-startup-instructions)
2. [Login Instructions & Local Demo Account Guidance](#2-login-instructions--local-demo-account-guidance)
3. [Step-by-Step Platform Walkthrough](#3-step-by-step-platform-walkthrough)
4. [Exact Verified Demonstration Scenarios (S1–S5)](#4-exact-verified-demonstration-scenarios-s1s5)
5. [Recommended Presentation Sequence (~12–15 Minutes)](#5-recommended-presentation-sequence-1215-minutes)
6. [Explaining Model Metrics & Limitations Accurately](#6-explaining-model-metrics--limitations-accurately)
7. [Historical Sensor Data vs. Live Hardware Distinction](#7-historical-sensor-data-vs-live-hardware-distinction)
8. [Troubleshooting & Fallback Steps](#8-troubleshooting--fallback-steps)
9. [Final Pre-Demo Checklist](#9-final-pre-demo-checklist)

---

## 1. Prerequisites & Local Startup Instructions

### System & Environment Prerequisites
- **OS / Shell:** Windows PowerShell (`5.1+`) with **Python `3.11 – 3.13`** and **Node.js `18+`** (`npm`)
- **FFmpeg on `PATH`:** Required by Audio DSP preprocessing and video/audio decoding (`ffmpeg -version` must succeed)
- **Internet Access on First Cold Run (unless already cached locally):** Downloads Hugging Face and ONNX weights (`BAAI/bge-small-en-v1.5`, `google/flan-t5-small`, `sentence-transformers/all-MiniLM-L6-v2`, `Systran/faster-whisper-small`, Silero VAD, and `rapidocr-onnxruntime`)
- **Backend & Frontend Environments:**
  - **Already configured on this demo host:** Global **Python `3.13.14`** (`uvicorn 0.52.4` and `backend/requirements.txt` packages installed directly; `backend/.venv` is not present locally), plus `BeyondVision_Frontend/node_modules`.
  - **Optional fresh-machine setup (per [README.md](../README.md#9-installation--local-setup)):** Create and activate `backend/.venv` (`python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`) and run `npm install` inside `BeyondVision_Frontend/`.
  - `IoT sensor/models/occupancy_rf.pkl` present (exists locally; or regenerate via Step 0 below if cloning fresh).

### Tracked Repository Assets vs. Local-Only / Runtime Prerequisites
- **Tracked in GitHub (available in a fresh clone):**
  - **Audio:** `BeyondVision_Audio_Module/Audio_Dataset/` (`Interview_Audio.wav`, `ES2008a.Mix-Headset.wav`, `Presentation_Audio.wav`) and `BeyondVision_Audio_Module/processed/` (`16 kHz` WAVs, `.txt`/`.json` transcripts, `.json` summaries for all `4` recordings including `Banking_Conversation`).
  - **Video (Sports & Lectures):** `BeyondVision_video_trained/runs/detect/BeyondVision/sports_detection/weights/best.pt`, `BeyondVision_video_trained/dataset/` (`48` images), and `BeyondVision_video_trained/lecture_system/` (`transcripts/`, `chunks/`, `summaries/`, `vector_db/lectures.index`).
  - **Text:** `BeyondVision_Text_Trained/04_Outputs/Text_Module/` (`extracted_text/`, `cleaned_text/`, `chunks/all_chunks.json`) and `BeyondVision_Text_Trained/03_Models/Text_Module/faiss_index/`.
  - **Sensor:** `IoT sensor/Occupancy_Estimation.csv` and training script `IoT sensor/train_occupancy.py`.
- **Not Included in GitHub (Local-Only, Generated Locally, or Cached at Runtime):**
  - **Lab PPE assets (required locally for Lab PPE mode & Scenario S1):** `BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/` (`weights/best.pt` Ep 15 checkpoint, `results.csv`, `ppe_evaluation_report.json`, SVG/JPG plots), `ppe_ablation_phase64/`, and `BeyondVision_video_trained/ppe_dataset/` (`45` valid + `29` test frames).
  - **Sensor Random Forest model:** `IoT sensor/models/occupancy_rf.pkl` (generated locally via `train_occupancy.py`).
  - **Untracked root dataset folders & large media:** `Audio_Dataset/`, `Document_Dataset/`, `Images_Dataset/`, `Sensor_Dataset/`, `Video_Dataset/` (including `Banking_Conversation.WAV`, `149.69 MB`, omitted due to GitHub's `100 MiB` limit).
  - **External model caches & runtime state:** Downloaded Hugging Face / Silero VAD / RapidOCR models, `backend/.auth_secret`, optional `backend/.env`, and `backend/runtime/` (including `video_analyses.json`, which starts empty on a fresh clone — run at least one analysis in `/dashboard/video` before expecting **Video Detection** results in Global Search or stored YOLO records in **Scenario S1**).

### Exact Startup Commands (Run from Repository Root `Beyond_Vision`)

#### Step 0 — Ensure Sensor Random Forest Checkpoint Exists (Only if missing on a fresh setup)
If you created an optional `backend\.venv`, activate it first (`.\.venv\Scripts\Activate.ps1`); on the currently configured global Python `3.13` demo host, run directly:
```powershell
cd backend
python "..\IoT sensor\train_occupancy.py" "..\IoT sensor\Occupancy_Estimation.csv"
```
*Creates/verifies `IoT sensor\models\occupancy_rf.pkl`.*

#### Terminal 1 — Start FastAPI Backend (`127.0.0.1:8000`)
*(Using `python -m uvicorn` works reliably in both global Python `3.13` and an activated `.venv`.)*
```powershell
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Wait **15–35 seconds** on CPU until both log lines appear before clicking in the UI:
- `Text Intelligence FAISS + models pre-warmed.`
- `Application startup complete.`

#### Terminal 2 — Start React + Vite Frontend (`127.0.0.1:5173`)
```powershell
cd BeyondVision_Frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
Open **`http://127.0.0.1:5173`** in Chrome or Edge. *(Vite proxies `/api/*` and `/media/*` directly to `http://127.0.0.1:8000`.)*

---

## 2. Login Instructions & Local Demo Account Guidance

1. Opening `http://127.0.0.1:5173/` displays the public **Landing Page** (`/`). Click to enter the workspace (or navigate directly to `/login`). Attempting to visit `/dashboard` while signed out redirects cleanly to `/login`.
2. On `/login`:
   - In the **Local Demo Account** box below the form, click **`Use Demo Email`** to auto-fill **only** the **Email or Username** field (`demo@beyondvision.ai`) — it does **not** fill the password. (Alternatively, type `demo@beyondvision.ai` or username `beyondvision` manually.)
   - Separately type the **local demo password supplied outside public documentation** into the **Password** field (verified server-side against a salted `bcrypt` hash; omitted from all public docs and client bundles).
   - Optionally leave **`Remember Me (7 days)`** checked and click **`Sign In`**.
   - Auth uses an `HttpOnly` signed `bv_session` cookie (`POST /api/auth/login`), protecting all dashboard routes and `/media/*` static media mounts.
3. **Optional Security Walkthrough — Local Demo OTP Password Reset (`/forgot-password`):**
   - If the reviewer asks about password recovery, click **`Forgot Password?`**.
   - With `DEMO_OTP_MODE=true` (local default), requesting a 6-digit OTP renders an on-screen prototype banner showing the generated code and explicitly noting that **no actual email was sent** (`5`-minute expiry, `5`-attempt limit, session invalidation across tokens upon reset).
4. **Sign Out Verification (End of Demo):**
   - Clicking **`Sign Out`** in the top navigation bar calls `POST /api/auth/logout`, returns `/api/overview` and `/media/*` requests to `401 Unauthorized`, and serves protected media with `Cache-Control: no-store`.

---

## 3. Step-by-Step Platform Walkthrough

### 3.1 Overview (`/dashboard`) & Global Search (`Layout.tsx`)
- **What to show:**
  - Top KPI cards (`Dataset Items` count across all 4 modalities) and the `Open Cross-Modal AI` header button.
  - Four modality summary cards (**Audio Intelligence**, **Video Intelligence**, **Text Intelligence**, **Sensor Intelligence**) reflecting live backend counts. Notice the **Video Intelligence** card explicitly lists both **Sports YOLOv11n** and the experimental **Lab PPE YOLOv11n (Epoch 15)** note (`advisory only; No Gloves has 0 unseen eval targets`).
  - **Global Search Bar** in the top bar: type queries to search simultaneously across Audio transcripts (`Transcript`), MIT Lecture transcripts (`Transcript`), stored Sports/PPE analyses (`Video Detection`), indexed PDFs (`Indexed Document`), and UCI Sensor summaries/anomalies (`Dataset Statistic`), along with the bottom unsynchronized-sources footer.

### 3.2 Audio Intelligence (`/dashboard/audio`)
- **Route:** Sidebar -> **`Audio Intelligence`** (`/dashboard/audio`)
- **Exact controls & flow:**
  1. **Audio Dataset & Processed Recordings:** Select `Presentation_Audio.wav`, `Interview_Audio.wav`, or `ES2008a.Mix-Headset.wav` (`Banking_Conversation` is also available via its processed `16 kHz` WAV and transcript).
  2. **Upload & Process Audio:** Point out the configurable CPU controls:
     - **Whisper Model:** `tiny`, `base`, `small (default)`, `medium`
     - **Buzz / Hum Notch:** `Auto (Conservative 50/60 Hz)`, `50 Hz (Manual India)`, `60 Hz (Manual US / NTSC)`, `Off`
     - **Noise Reduction:** `Off (Preserve Natural)`, `Light (Stationary Hum)`, `Adaptive (Campus Noise)`
     - Checkboxes: **`High-Pass (85 Hz)`** and **`Silero VAD`**
     - Buttons: **`Run Full Pipeline on "<id>"`**, **`Preprocess Only`**, **`Regenerate Summary`**
  3. **Original vs Preprocessed Audio Comparison:** Use both HTML `<audio>` players side by side (`Original Input Audio` vs. `Processed 16 kHz WAV`), plus filter badges (`Auto Hum: Clean` or `Detected 50/60 Hz Hum`, `RMS dBFS`).
  4. **Timestamped Transcript & Summary:** Search inside the transcript, inspect `[MM:SS – MM:SS]` segments (note disclaimer: *Speaker diarization is not supported by audio_pipeline.py*), and point out **`Copy`**, **`TXT`**, and **`JSON`** exports.
  5. **Ask Your Audio:** Click any suggested pill (e.g., `"What did the speaker say about communication or cyber bullying?"` or `"What advice or key statements were shared?"`) or type a custom question; verify **`[HH:MM:SS]` timestamp + similarity score** citations below the answer.
  6. **Speech Recognition Evaluation (WER):** Inspect precomputed WER cards (`Interview` & `Presentation`) or run the live `0–90 s` WER evaluator against reference text (*note: CER is not implemented*).

### 3.3 Video Intelligence (`/dashboard/video`)
- **Route:** Sidebar -> **`Video Intelligence`** (`/dashboard/video`)
- **Tab 1 — `Sports & PPE Detection (YOLOv11)`:**
  1. Show the **`Detection Model`** toggle at the top of **`Upload Video / Image for YOLOv11`**:
     - **`Sports YOLOv11n`** (default): Click **`Detect`** on any image under **`Roboflow Test & Val Sports Dataset Frames`** (e.g., `val` or `test` Football/Running/Skating frame) or upload an MP4/AVI/MOV/JPG/PNG (`Clarity Enhancement`: `Auto (Blurry / Dark Only)`, `Always Enhance`, `Off (Raw Frames)`, `LAB CLAHE`, `Mild Deblur`).
     - Switch to **`Lab PPE YOLOv11n`**: Note the banner stating **`Experimental Epoch 15 checkpoint: defaults to raw frames (enhance=off, conf=0.25). No Gloves has 0 unseen test targets.`** and the checkbox **`Retrieve Referenced OSHA 3404 Guidance (Text RAG)`**.
  2. Under **`Prepared Sequence-Disjoint Lab PPE Frames (Valid 019 & Test 001)`**, click **`Detect PPE`** on any `valid` or `test` frame.
  3. Inspect **`Detection Results`** (scroll down):
     - **Top Badges:** Model badge (`Lab PPE YOLOv11n` or `Sports YOLOv11n`), `Enhanced: X/Y`, raw class counts (`Person: N`, `Lab Coat: N`, `Glasses: N`, `Mask: N`, `Shoes: N`, etc.), and `Total`.
     - **`Model Observation — Advisory PPE Assessment`** (kept strictly separate from raw boxes): Overall status badge (`Detected PPE`, `Possible PPE Concern`, or `Uncertain / Insufficient Evidence`), per-category breakdown, **`Conflict Resolution Notes`** (if contradictory positive + negative boxes overlap), **`Uncertainty & Image Quality Warnings`**, and **`Referenced OSHA Guidance (Text RAG — Informational Only)`** showing `OSHA 3404 Laboratory Safety Guidance · Page <N>`, section, trigger terms, and verbatim excerpt.
     - **`Frame View`** (`Annotated` / `Enhanced` / `Original`) + click any frame card to open the **side-by-side Original vs. Enhanced Lightbox** with **Laplacian variance (`Lap <score>`)** and blur warnings (`severe_blur_warning`).
  4. Below the frames, point out **`Training Metrics`** (`20 Epochs` for Sports vs. `16 Epochs · Best Epoch 15` for PPE) and **`Saved Validation Plots`** (`.svg`/`.jpg` charts clickable in the lightbox).
  5. **`Ask Questions About Video (YOLO Detections)`:** Click `"Summarize detected PPE and uncertainties."` or `"What OSHA guidance was referenced for these detections?"` to show grounded Q&A over the active analysis.
- **Tab 2 — `Lecture Video RAG (3)`:**
  - Switch tabs in the header, select one of MIT 6.0001 **Lectures 1–3**, inspect the Markdown summary and `[<s>]` transcript segments, and click a suggested pill (`"What is a variable in Python?"`, `"How does bisection search work?"`, `"Explain strings and branching."`).

### 3.4 Text Intelligence (`/dashboard/text`)
- **Route:** Sidebar -> **`Text Intelligence`** (`/dashboard/text`)
- **Exact controls & flow:**
  1. **Indexed Library (`5` Core Documents):** Inspect MIT 6.0001 Lectures 1–3, `OSHA 3404 Laboratory Safety Guidance`, and `CDC Heads Up Concussion in Youth Sports` across `201` base FAISS chunks.
  2. **Printed OCR Upload & Editable Review Workflow:**
     - Point out **`Review Before Index`** (enabled by default) and **`OCR Mode`** (`Auto (Native PDF + OCR on scanned)`, `Force Printed OCR on all PDF pages`, `Off (Native text only)`).
     - When uploading a scanned PDF or `.png`/`.jpg`/`.jpeg` image, `/api/text/ocr-extract` opens **`OCR Review & Edit Before FAISS Indexing`** with a **`Pending Review (Not Indexed)`** badge, **`Mean Conf`** badge, editable document title, per-page confidence warning (`< 0.65`), and **`Discard`** / **`Confirm & Index into FAISS`** buttons. *(Note: CPU handwriting recognition via TrOCR was evaluated and deferred.)*
  3. **`Hierarchical Summarization` (`Map-Reduce` via FLAN-T5-small):** Switch between `summary`, `key points`, and `study notes` and click **`Generate summary`** / **`Generate key points`** / **`Generate study notes`** (note `~19–42 s` CPU latency on full documents).
  4. **`Ask Your Documents & Cross-Document Reasoning`:**
     - Click `"Summarize the OSHA laboratory hierarchy of controls."` or `"What should a coach do if an athlete has a possible concussion?"` (triggers single-doc RAG with `document_name · p.<N> (score)` citation badges).
     - Toggle **`Cross-Document Comparison Mode`** or click `"Compare laboratory safety precautions with sports safety precautions."` (`Compare Docs`) to demonstrate multi-document synthesis (`OSHA 3404` + `CDC HEADS UP`).

### 3.5 Sensor Intelligence (`/dashboard/sensor`)
- **Route:** Sidebar -> **`Sensor Intelligence`** (`/dashboard/sensor`)
- **Important header badge:** Always point out the amber **`Dataset-Based Analysis`** badge and subtitle (*offline CSV/Excel analytics & Random Forest inference; no live hardware stream*).
- **Exact controls & flow:**
  1. **Summary KPIs & Stats:** `10,129` chronological readings from `Occupancy_Estimation.csv` (`Avg Temperature`, `Avg CO2`, `Avg Light`, `Avg Sound`), plus `.csv`/`.xlsx`/`.xls` upload box.
  2. **`Manual Occupancy Predictor (occupancy_rf.pkl)`:**
     - Click the 3 preset pills in sequence: **`Empty room (night)`** -> **`Just left`** -> **`Lecture in progress`**, or adjust sliders (`temp_avg`, `light_avg`, `sound_avg`, `S5_CO2`, `S5_CO2_Slope`, `Motion (PIR)`, `Hr`) and click **`Run Occupancy Prediction`** to view `Occupied`/`Empty`, predicted people count (`0–3`), `Confidence`, `P(Occupied)`, and per-count probability badges.
  3. **Charts & Time-Split Confusion Matrix:** Show `CO2 (ppm) & Occupancy Count Over Time`, `Feature Importances (Random Forest)`, `Hourly Occupancy Rate & Temperature`, and `Time-Based Evaluation (Last 20% Split)` (adjustable via `Tail %` slider `5–50%`).
  4. **`Threshold Anomalies & Sensor Observations`:** Inspect peak values with timestamps (e.g., `CO2 > 800 ppm`, peak `1270.0 ppm`).

### 3.6 Cross-Modal AI (`/dashboard/assistant`)
- **Route:** Sidebar -> **`Cross-Modal AI`** (`/dashboard/assistant`)
- **Exact controls & flow:**
  - Toggle modality chips (**Audio**, **Video**, **Text**, **Sensor**) or leave all active; use the 6 suggested prompt pills or custom questions (>= 3 chars).
  - For every answer, point out these four verification layers (displayed top to bottom):
    1. **Verdict & Generation Badges:** **`Evidence: Direct / Sufficient`**, **`Evidence: Partial / Indirect`**, or **`Evidence: Insufficient`**, paired with **`FLAN-T5 Grounded`**, **`Extractive Fallback`**, or **`Refusal (Insufficient)`**.
    2. **Synthesized Answer:** Coherent multi-source summary (or extractive grounded fallback if FLAN-T5 output is empty or ungrounded).
    3. **Grouped Evidence Cards & Claim Grounding:** Modality groups (**`Audio Evidence`**, **`Video & YOLO Evidence`**, **`Text Document Guidance`**, **`Sensor / IoT Evidence`**) with kind badges (**`Transcript Excerpt`**, **`Model Prediction`**, **`Document Guidance`** / **`Document Guidance (OCR)`**, **`Observed Data`**), exact source label + locator (`[HH:MM:SS - HH:MM:SS]`, `p.<N>`, frame/timestamp), modality-specific score, verbatim excerpt, and **`Claim-Level Grounding & Citations`** (`Supported` / `Partially supported` / `Unsupported`).
    4. **`Cross-Source Relationships, Conflicts & Scope Notes`:** Per-modality availability pills plus explicit distinction between complementary facts, distinct topics from independent sources, `Person`/`person` Video-vs-Sensor discrepancies, and unsynchronized scope disclosures.

### 3.7 Analytics & Reports (`/dashboard/analytics`)
- **Route:** Sidebar -> **`Analytics & Reports`** (`/dashboard/analytics`)
- Show the top cross-modality benchmark chart, the 4 module cards (including **`Table View` / `Raw MD`** toggle on **Text Module — 22-Case RAG Report**), and scroll to **`Video Module — Lab PPE YOLOv11n (Experimental Epoch 15 Checkpoint)`**:
  - Highlight the 3 explicitly separated columns: **`Training Log (results.csv Epoch 15)`**, **`Validation Split (Sequence 019 · 45 imgs)`**, and **Held-Out Test Split (`Sequence 001 · 29 imgs`)**.
  - Point out small-object vs. large-object breakdown and the per-class table emphasizing **`No Gloves` (`0` unseen targets / `N/A`)**, `No Mask` (`6` test boxes), and `No Glasses` (`3` test boxes).

### 3.8 Settings (`/dashboard/settings`)
- **Route:** Sidebar -> **`Settings`** (`/dashboard/settings`)
- Show the `Backend: ok` badge, demonstrate **`Switch to Light Mode` / `Switch to Dark Mode`** (verifies accessible contrast across both themes), and explicitly show the amber **`Local Preference Storage Notice (Prototype Boundary)`** banner clarifying that `Default Whisper Model`, `YOLOv11 Confidence Threshold`, `Video Frame Sampling Interval (seconds)`, and `Text RAG Top-K Chunks` are persisted locally in runtime JSON and **not** wired to override active inference defaults.

---

## 4. Exact Verified Demonstration Scenarios (S1–S5)

All prompts and assertions align with [test_milestone_7_3.py](../backend/tests/test_milestone_7_3.py) and [backend/README.md](../backend/README.md#7-local-demonstration-runbook-prototype).

> **Verification Provenance Labels Used Below:**
> - **Live-Browser-Verified (Prior Snapshot):** Directly rendered in the running local browser UI on the Milestone 7.3/9.2 snapshot (`docs/images/`); live servers were not started during this final documentation pass.
> - **Automated-Test Expectation:** Verified via `FastAPI TestClient` in `backend/tests/test_milestone_7_3.py` (`32/32` passing on the completed local snapshot).
> - **Code-Verified Behavior:** Verified directly from backend/frontend source code (`cross_modal_service.py`, `Layout.tsx`, `main.py`).

### Precondition for Scenario S1 & Global Search `Video Detection`
On a fresh environment, run **Step 1 below on `/dashboard/video` first** before running S1 on `/dashboard/assistant` or searching `"lab coat ppe"` in Global Search, because `backend\runtime\state\video_analyses.json` starts empty.

| Scenario | Modalities & Route | Exact Input / Sample / Prompt | Expected Behavior, Verification Label & Where to Inspect Citations |
| :--- | :--- | :--- | :--- |
| **S1 — Lab PPE + OSHA** *(Requires local PPE assets)* | 1. `/dashboard/video` (**Lab PPE YOLOv11n**)<br>2. `/dashboard/assistant` (`Video + Text`) | 1. Click **`Detect PPE`** on any `valid` or `test` image in `Prepared Sequence-Disjoint Lab PPE Frames` (ensure `Retrieve Referenced OSHA 3404 Guidance` is checked).<br>2. On `/dashboard/assistant`, click **`Lab PPE + OSHA`** chip:<br>*"Compare stored Lab PPE YOLO observations (gloves, lab coat, glasses, mask, shoes) with referenced OSHA 3404 laboratory safety guidance."* | 1. **Video UI & Assistant Core Flow `[Live-Browser-Verified (Prior Snapshot) + Automated-Test Expectation]`:** On Video page (`docs/images/03a–03d`), raw boxes stay separate from **`Model Observation — Advisory PPE Assessment`** and **`Referenced OSHA Guidance`** (`OSHA 3404 Laboratory Safety Guidance · Page <N>` + excerpt). On Assistant (`docs/images/06a–06c`), retrieves PPE `yolo_detection` + `OSHA 3404` (`p.<N>`), showing **Evidence Cards**, **Relationship/Gap Notes**, and **Claim Grounding**.<br>2. **Mixed-Class Safeguard Guarantees (`Shoes`, `Mask`, `No Gloves`) `[Automated-Test Expectation]`:** `test_milestone_7_3.py` pairs real Ep 15 inference with a multi-class PPE record verifying disclosure of **Epoch 15**, **`No Gloves` `0` unseen targets**, **`Shoes` = shoe presence only**, **`Mask` = face covering presence only**, and **unsynchronized** sources. |
| **S2 — Audio + Text** | `/dashboard/assistant` (`Audio + Text`) | *"Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance."* | **`[Automated-Test Expectation + Code-Verified Behavior]`** Retrieves `Presentation_Audio` (`[HH:MM:SS - HH:MM:SS]`, `transcript_excerpt`) alongside `OSHA 3404 Laboratory Safety Guidance` (`p.<N>`, `document_chunk`). Cross-source notes explicitly mark them as **distinct topics** from **separate, unsynchronized sources** rather than falsely merging them. Inspect timestamps and page locators in **Evidence Cards**. |
| **S3 — Sensor + Text** | 1. `/dashboard/sensor`<br>2. `/dashboard/assistant` (`Sensor + Text`) | 1. Click **`Lecture in progress`** preset on Sensor predictor (`temp_avg=26.8`, `S5_CO2=950.0`).<br>2. On `/dashboard/assistant`, ask (`test_milestone_7_3.py` prompt):<br>*"Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 laboratory safety guidance."*<br>*(Or click the **`Sensor + Text`** suggested chip for CO2/temperature peaks vs. OSHA 3404.)* | **`[Automated-Test Expectation + Code-Verified Behavior]`** *(Sensor KPI/predictor UI also `[Live-Browser-Verified (Prior Snapshot)]` in `05_sensor_historical_prediction_desktop.png`)*: Predictor returns `Occupied` + count probabilities; Assistant retrieves `Occupancy_Estimation.csv` (`2017-12-...` / `2018-01-...` date locator, peak CO2 `1270.0 ppm`) + `OSHA 3404` (`p.<N>`), explicitly marking sensor values as **historical environmental logs** (**not synchronized**, not live IoT hardware). |
| **S4 — Insufficient & Contradictory Evidence Guards** | `/dashboard/assistant` (`All Modalities`) | **A (Out-of-domain):** *"How do you bake a chocolate souffle on Mars permafrost?"*<br>**B (Zero-person clip vs Sensor, fixture-backed test case):** *"Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?"* | **A `[Automated-Test Expectation + Code-Verified Behavior]`:** Displays **`Evidence: Insufficient`** badge (`Refusal (Insufficient)`), `0` evidence items, deterministic insufficiency statement, and `0` fabricated claims.<br>**B `[Automated-Test Expectation (Fixture-Backed)]`:** When a `0`-person `video_analyses.json` fixture (`EmptyLab_clip.mp4`) is queried with `Video + Sensor`, cross-source notes flag `0 'person'` vs. occupied historical sensor readings as an **unsynchronized potential discrepancy**, never a confirmed same-room contradiction. |
| **S5 — Unified Search & Media Security** | Global Search bar (`Layout.tsx`), `/dashboard/analytics`, `/dashboard/settings`, **`Sign Out`** | Test exact Global Search queries:<br>• `"CO2 room occupancy"` (`Dataset Statistic`)<br>• `"OSHA laboratory safety"` (`Indexed Document`)<br>• `"Excel"` (`Transcript`)<br>• `"python"` (`Transcript`)<br>• `"lab coat ppe"` (`Video Detection`, after S1)<br>• `"zxqvknonsense991"` (`0` results — noise filter) | **API Search, `/media/*` HTTP `206` + `Cache-Control: no-store`, and `Sign Out` `401` `[Automated-Test Expectation + Code-Verified Behavior]`**; **Overview, Analytics PPE splits, Settings notice, Mobile Global Search & Mobile Assistant UI `[Live-Browser-Verified (Prior Snapshot)]`** (`docs/images/01, 07a–07c, 08, 09, 10`). Each valid query groups hits with provenance footer; nonsense query returns `0` hits; `/media/*` returns `401` after **`Sign Out`**. |

---

## 5. Recommended Presentation Sequence (~12–15 Minutes)

| Time | Segment | Screen / Route | Key Talking Points |
| :--- | :--- | :--- | :--- |
| **0:00 – 1:30** | **Intro & Architecture Overview** | `/login` -> `/dashboard` | Explain campus problem & CPU-only internship prototype scope. Sign in with `Use Demo Email` + separate password. Show the 4 modality cards and note that datasets are independent and unsynchronized. |
| **1:30 – 3:00** | **Unified Navigation & Global Search** | Top Global Search bar | Search `"OSHA laboratory safety"`, `"Excel"`, `"python"`, and `"CO2 room occupancy"` to show all modalities share one searchable backend + provenance banner. |
| **3:00 – 5:00** | **Audio DSP & Timestamped Q&A** | `/dashboard/audio` | Play `Original Input Audio` vs. `Processed 16 kHz WAV` (`Auto 50/60 Hz` + `85 Hz HPF`). Show `[HH:MM:SS]` transcript search/export, click one `Ask Your Audio` pill, and mention WER (`6.44%` clean Interview; transparent noisy Presentation caveat). |
| **5:00 – 7:30** | **Video Clarity, PPE (Exp.) + OSHA & Lecture RAG** | `/dashboard/video` | Show Sports YOLOv11n default first + Original vs. Enhanced Lightbox (`Laplacian`). Switch to **Lab PPE YOLOv11n**, run **Detect PPE** on a `Valid 019` or `Test 001` frame -> highlight advisory separation, `Epoch 15`/`No Gloves` warnings, and linked **OSHA 3404** excerpts. Briefly click **Lecture Video RAG** tab (`"How does bisection search work?"`). |
| **7:30 – 9:00** | **Text OCR Review & Cross-Doc RAG** | `/dashboard/text` | Show `5` indexed docs (`201` chunks), explain editable **OCR Review & Edit Before FAISS Indexing** (`Review Before Index` toggle; TrOCR handwriting deferred), run one cross-doc/single-doc question highlighting `OSHA 3404 · p.<N>` badges. |
| **9:00 – 10:15** | **Historical Sensor Analytics & RF Predictor** | `/dashboard/sensor` | Emphasize **`Dataset-Based Analysis`** (historical `2017–2018` CSV, **no live IoT hardware**). Click **`Empty room (night)`** then **`Lecture in progress`** to demo offline RF prediction + `CO2` peak anomalies (`1270.0 ppm`). |
| **10:15 – 12:45** | **Cross-Modal AI Brain (S1, S2, S4)** | `/dashboard/assistant` | Run **S1 (`Lab PPE + OSHA`)** (uses frame analyzed at 5:00!), **S2 (`Audio + Text`)**, and **S4 (`Mars permafrost` guard)**. Show **Evidence Cards**, **Relationship/Conflict Notes**, and **Claim Grounding**. |
| **12:45 – 14:30** | **Quantitative Benchmarks, Boundary Notices & Close** | `/dashboard/analytics` -> `/dashboard/settings` | Show Training vs. Validation (`seq 019`) vs. Held-Out Test (`seq 001`) PPE split comparison and `No Gloves` (`0` unseen targets) transparency. Show Settings Light/Dark toggle, **`Local Preference Storage Notice`**, and **`Sign Out`** session invalidation. |

---

## 6. Explaining Model Metrics & Limitations Accurately

| Metric / Area | Exact Reported Numbers to Cite | How to Frame Accurately to Reviewers |
| :--- | :--- | :--- |
| **Test & Build Suite** | `32 / 32` backend tests (`226.700 s` CPU); `tsc -b && vite build` (`0` errors) | Verified on the **completed local project snapshot**; does not guarantee untracked optional local assets exist in a fresh GitHub clone. |
| **Audio ASR (WER)** | Clean `0–90 s`: `6.87% -> 6.44%` (`Interview`), `23.10% -> 22.38%` (`Pres.`); `50 Hz` hum suppressed by `80.7 dB` / `76.0 dB` | State transparently that **noisy `Presentation_Audio` regressed** (`37.55% -> 42.24%`) under auto denoise+VAD, which is why **High-Pass**, **Notch**, **Noise Reduction**, and **Silero VAD** stay independently toggleable. No speaker diarization. |
| **Video Blur & Sports YOLO** | Sports (`48` imgs, `20` epochs): `mAP@50 = 67.40%`, `P = 78.79%`, `R = 65.04%` | Explicitly distinguish sharpness score changes (`Laplacian variance`) from true semantic quality: under `Gaussian k7` blur ablation (`4` imgs), recall dropped `1.0 -> 0.75` raw / `0.6875` enhanced — **sharpening cannot recover detail lost to severe blur**. |
| **Lab PPE YOLOv11n (Ep 15)** | **Training CSV (Ep 15 in-loop):** `84.60%` val `mAP50`<br>**Unseen Val (`seq 019`, 45 imgs):** `mAP50 = 83.73%`, `P = 72.31%`, `R = 83.90%`<br>**Unseen Test (`seq 001`, 29 imgs):** `mAP50 = 80.49%`, `P = 74.76%`, `R = 72.09%` (`161.71 ms/img`) | Never present Ep 15 as production-ready or report Training CSV metrics as unseen accuracy. Emphasize: **`No Gloves` has `0` unseen Val/Test targets (`N/A`)**; **`No Mask`** (`6` boxes, `mAP50 = 32.8%`, `R = 16.2%`) and **`No Glasses`** (`3` boxes, `mAP50 = 53.7%`) are weak; **`Shoes`** != chemical/protective footwear compliance; **`Mask`** != respirator fit. |
| **Text RAG & OCR** | `22` eval cases (`201` chunks): Q&A `Recall@5 = 1.0`, `Faithfulness = 1.0`, `Cite Acc = 1.0` (`8.14 s`); Cross-Doc `Recall = 1.0` (`19.18 s`); Summary `Coverage = 0.933` (`41.92 s`) | OCR handles **printed/scanned** documents with mandatory human review (`Confirm & Index`). `microsoft/trocr-small-handwritten` handwriting recognition was benchmarked on CPU and **deferred**; **Map-Reduce summaries take ~19–42 s on CPU**. |
| **Sensor Random Forest** | Chronological final `20%` test split (`2,026` / `10,129` rows): Binary Accuracy `98.32%` (`P_occ = 100.0%`, `R_occ = 87.64%`), Count Acc `93.34%` | Evaluated offline on `2017-12-22` to `2018-01-11` UCI logs (**no live IoT sensor feed**; **Live Sensor Replay** from Original Phase 5 remains deferred). |
| **Settings Isolation** | Whisper, YOLO conf, Video interval, Text Top-K | Saved to local runtime JSON only — **not connected** to active inference defaults (disclosed in Overview & Settings). |

---

## 7. Historical Sensor Data vs. Live Hardware Distinction

Make this point unmistakable during any Sensor or Cross-Modal demonstration:
- **What Sensor Intelligence actually uses:** A static historical UCI dataset (`IoT sensor\Occupancy_Estimation.csv`, `10,129` rows spanning `2017-12-22` through `2018-01-11`), optional user-uploaded `.csv`/`.xlsx` logs, and offline Random Forest inference (`occupancy_rf.pkl`) driven by manual sliders or the 3 presets (`Empty room (night)`, `Lecture in progress`, `Just left`).
- **What it is NOT:** There is **no MQTT/WebSocket/hardware IoT stream**, no live building telemetry, and **Live Sensor Replay** was deferred (not implemented).
- **In Cross-Modal AI (`S3`, `S4`):** Sensor evidence is tagged `origin: "sensor_dataset"` and `synchronized: false`. When paired with Video or Text, Beyond Vision explicitly notes that timestamps (`2017–2018`) are historical environmental logs rather than real-time observations of the same room.

---

## 8. Troubleshooting & Fallback Steps

| Issue During Setup / Demo | Root Cause | Immediate Resolution / Fallback |
| :--- | :--- | :--- |
| **Lab PPE toggle missing / gallery empty / S1 returns no PPE detection** | `ppe_detection\weights\best.pt` or `ppe_dataset\` is untracked on GitHub and missing locally. | Confirm whether the untracked PPE files were supplied locally. **Fallback:** Demonstrate **Sports YOLOv11n** + **Lecture Video RAG** on `/dashboard/video`, and run **S2 (`Audio + Text`)**, **S3 (`Sensor + Text`)**, and **S4 (`Mars permafrost` guard)** on `/dashboard/assistant`. |
| **Cross-Modal `S1` or Global Search `"lab coat ppe"` finds no Video Detection** | `backend\runtime\state\video_analyses.json` starts empty before any YOLO run. | Go to `/dashboard/video`, switch to **Lab PPE YOLOv11n**, run **`Detect PPE`** on any prepared image once, then retry **S1** or Global Search. |
| **Sensor predictor fails (`occupancy_rf.pkl` missing)** | `IoT sensor\models\occupancy_rf.pkl` is untracked and not yet generated. | Run `python "..\IoT sensor\train_occupancy.py" "..\IoT sensor\Occupancy_Estimation.csv"` in `backend\` using your project Python environment, then restart backend if needed. |
| **Cold startup takes 20–40 s or downloads fail offline** | First run loads/downloads Hugging Face models (`BGE-small`, `FLAN-T5-small`, `all-MiniLM-L6-v2`, `faster-whisper`) and ONNX OCR weights. | Wait for `Application startup complete.` before opening routes; on offline demo machines, pre-warm once with internet access beforehand so Hugging Face/ONNX caches exist locally. |
| **Audio processing fails immediately** | `FFmpeg` is not installed or missing from system `PATH`. | Verify `ffmpeg -version` in PowerShell; install FFmpeg and restart the backend terminal so updated `PATH` takes effect. |
| **Summarization / Whisper / Cross-Modal takes 10–42 s** | Normal CPU-only inference latency (`int8` Faster-Whisper + sequential `FLAN-T5-small` Map-Reduce). | Warn the audience beforehand for full-document summarization and live Whisper runs; rely on pre-processed transcripts or pre-run an image/question if tight on time. |
| **`401 Unauthorized` on `/media/*` or `429 Too Many Requests`** | Unauthenticated/logged-out session cookie or heavy-inference rate limit triggered from rapid clicking. | Sign back in via `/login`, or wait briefly for the sliding-window limiter before retrying. |

---

## 9. Final Pre-Demo Checklist

Run through this checklist **15 minutes before presenting**:

- [ ] **FFmpeg & Environments Verified:** `ffmpeg -version`, configured global Python (`3.13`) or optional `backend\.venv` with `backend\requirements.txt`, and `BeyondVision_Frontend\node_modules` installed.
- [ ] **Local Assets Checked:**
  - [ ] `IoT sensor\models\occupancy_rf.pkl` present (run `train_occupancy.py` if absent).
  - [ ] Untracked Lab PPE assets (`BeyondVision_video_trained\runs\detect\BeyondVision\ppe_detection\weights\best.pt` and `BeyondVision_video_trained\ppe_dataset\`) present locally if demoing Lab PPE & **S1**.
- [ ] **Servers Started & Warmed:**
  - [ ] Backend (`127.0.0.1:8000`) shows `Text Intelligence FAISS + models pre-warmed.` and `Application startup complete.`
  - [ ] Frontend (`127.0.0.1:5173`) loads Landing Page (`/`) cleanly in browser.
- [ ] **Demo Login & Warmup State Ready:**
  - [ ] Local demo password obtained separately and tested at `/login` (`demo@beyondvision.ai`).
  - [ ] Run **1 Lab PPE frame** in `/dashboard/video` right before the presentation (so `video_analyses.json` is populated for **S1** and Global Search `"lab coat ppe"`), OR note you will run it live at minute `5:00`.
- [ ] **Browser Cleanliness:** Close unrelated tabs, check zoom (`100%`), confirm dark or light theme preference.
- [ ] **Presenter Disclosure Notes Ready:** Remember to explicitly state:
  - Datasets are **independent and unsynchronized**.
  - Sensor data is **historical CSV (`2017–2018`)**, not live IoT hardware.
  - Lab PPE YOLOv11n is an **experimental Epoch 15 advisory prototype** (`No Gloves` has `0` unseen eval targets).
  - Settings preferences are **local-only** and not wired to inference defaults.

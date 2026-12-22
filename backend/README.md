# Beyond Vision — Unified FastAPI Backend

Modular FastAPI backend powering **Beyond Vision — Multi-Sensory Campus AI** across Audio, Video, Text, IoT Sensor, and Cross-Modal Reasoning, wired directly to `BeyondVision_Frontend`.

## 1. Architecture
```text
backend/
├── app/
│   ├── main.py                      # FastAPI app, CORS, /media mounts, routers
│   ├── core/
│   │   ├── config.py                # Module paths, CORS origins, auth/OTP settings
│   │   ├── logging.py               # Structured logging
│   │   ├── security.py              # bcrypt hashing, HMAC OTPs, signed HttpOnly cookies
│   │   └── state.py                 # Persisted settings, activity log, chat history
│   ├── models/
│   │   └── schemas.py               # Pydantic request schemas
│   ├── utils/
│   │   └── file_validation.py       # Extension allowlist, size limit, safe path handling
│   ├── services/
│   │   ├── auth_service.py          # JSON demo user & OTP challenge store (dev-only)
│   │   ├── email_service.py         # Pluggable EmailDeliveryProvider (Demo + SMTP stub)
│   │   ├── audio_service.py         # Wraps BeyondVision_Audio_Module
│   │   ├── video_service.py         # Wraps YOLOv11 best.pt + lecture_system/
│   │   ├── text_service.py          # Wraps BeyondVision_Text_Trained RAG + runtime uploads
│   │   ├── sensor_service.py        # Wraps IoT sensor occupancy_rf.pkl + analytics
│   │   ├── vision_enhance_service.py # Blur/exposure scoring, LAB CLAHE, sharpening
│   │   └── cross_modal_service.py   # Fuses evidence across selected modalities
│   └── api/routes/
│       ├── auth.py                  # /api/auth/* (login, logout, me, forgot/verify/reset)
│       ├── system.py                # /api/health, /api/overview, /api/search, /api/settings
│       ├── audio.py                 # /api/audio/*
│       ├── video.py                 # /api/video/*
│       ├── text.py                  # /api/text/*
│       ├── sensor.py                # /api/sensor/*
│       └── cross_modal.py           # /api/cross-modal/*
├── tests/
│   └── test_api.py                  # Automated FastAPI TestClient integration suite
├── requirements.txt
└── .env.example
```

## 2. Setup Instructions
1. **System prerequisites:**
   - **Python 3.11 – 3.13** and **Node.js 18+**
   - **FFmpeg** installed and available on `PATH` (required by `audio_pipeline.py` and `extract_audio.py` to decode `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, and `.mp4` streams; verify with `ffmpeg -version`).

2. **Create and activate a Python virtual environment (recommended):**
   ```powershell
   cd Beyond_Vision\backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install backend dependencies** (from `Beyond_Vision/backend/`):
   ```powershell
   pip install -r requirements.txt
   ```
   Core Phase 1 audio dependencies included in `requirements.txt`: `faster-whisper>=1.0.3` (CPU `int8` + Silero VAD), `librosa>=0.10.2`, `soundfile>=0.12.1`, `noisereduce>=3.0.0`, and `scipy>=1.13.0`.  
   Phase 2 video/image enhancement & detection dependencies included in `requirements.txt`: `ultralytics>=8.4.0` and `opencv-python>=4.10.0` (runs CPU blur scoring, LAB CLAHE, conservative sharpening, optional mild Wiener deblurring, and YOLOv11n `best.pt`).  
   Phase 3 printed OCR dependencies included in `requirements.txt`: `rapidocr-onnxruntime>=1.2.3` (runs CPU ONNX DBNet/CRNN printed OCR on scanned PDF pages `< 50` selectable chars and `.png`/`.jpg`/`.jpeg` uploads while preserving native PyMuPDF text/table extraction).

   > **Note on Audio & Visual Limits:** Audio denoising/VAD helps buzzing recordings (`50/60 Hz` attenuation) cleanly on `auto`, while heavy `adaptive`/`light` denoising + VAD can clip quiet speech in some low-SNR clips (`AudioPage` keeps VAD and denoise independently toggleable). For blurry video frames, LAB CLAHE and conservative sharpening improve local contrast and mild defocus visibility, but cannot reconstruct semantic detail destroyed by severe blur.

4. **Model download requirements (first run):**
   On first startup / first audio transcription, the backend automatically downloads and caches models from Hugging Face (`HF_TOKEN` optional for faster downloads):
   - Text embeddings & RAG LLM: `BAAI/bge-small-en-v1.5`, `google/flan-t5-small`
   - Video lecture embeddings: `sentence-transformers/all-MiniLM-L6-v2`
   - Audio ASR (CPU `int8` + Silero VAD): `Systran/faster-whisper-small` (and/or `tiny`, `base`, `medium`)

5. **Ensure the IoT Sensor Random Forest model exists:**
   ```powershell
   python "..\IoT sensor\train_occupancy.py" "..\IoT sensor\Occupancy_Estimation.csv"
   ```

6. **Configure environment variables (optional):**
   Copy `.env.example` to `.env` inside `backend/`. Defaults work out of the box on `127.0.0.1:8000` with CORS allowed for `http://localhost:5173`.

## 3. Running Backend + Frontend Together
**Terminal 1 — FastAPI Backend (port 8000):**
```powershell
cd Beyond_Vision\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`

**Terminal 2 — React Frontend (port 5173):**
```powershell
cd Beyond_Vision\BeyondVision_Frontend
npm install
npm run dev
```
- Open `http://localhost:5173` (Vite automatically proxies `/api/*` and `/media/*` to `http://127.0.0.1:8000`).

## 4. API Endpoints Implemented
- **Auth (Public):** `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `POST /api/auth/forgot-password`, `POST /api/auth/verify-otp`, `POST /api/auth/reset-password`
- **System:** `GET /api/health` (public), `GET /api/overview`, `GET /api/search?q=`, `GET /api/settings`, `POST /api/settings` (authenticated)
- **Audio:** `GET /api/audio/overview`, `GET /api/audio/recordings/{stem}`, `GET /api/audio/media/{stem}?kind=raw|processed` (authenticated raw/processed comparison stream), `POST /api/audio/upload`, `POST /api/audio/process`, `POST /api/audio/ask`, `POST /api/audio/evaluate-wer`, `GET /api/audio/export/{stem}?fmt=txt|json`
- **Video:** `GET /api/video/overview`, `POST /api/video/upload`, `POST /api/video/analyze-yolo`, `POST /api/video/analyze-dataset-image`, `POST /api/video/process-lecture`, `POST /api/video/ask`
- **Text:** `GET /api/text/overview`, `GET /api/text/document?name=`, `POST /api/text/ocr-extract`, `POST /api/text/index-reviewed`, `POST /api/text/upload`, `POST /api/text/summarize`, `POST /api/text/ask`, `POST /api/text/cross-reason`
- **Sensor:** `GET /api/sensor/overview?dataset_id=&test_pct=`, `POST /api/sensor/upload`, `POST /api/sensor/predict`
- **Cross-Modal:** `GET /api/cross-modal/history`, `POST /api/cross-modal/ask`, `DELETE /api/cross-modal/history`

All `/api/*` endpoints except `/api/health` and `/api/auth/*` require an authenticated HttpOnly `bv_session` cookie.

## 5. Authentication & Demo Recovery (Local Development)
- **Demo Account:** Email `demo@beyondvision.ai` | Username `beyondvision` | Local demo password is supplied separately (verified against a salted `bcrypt` hash, omitted from public documentation, and never embedded in frontend code).
- **3-Stage Forgot Password (Demo OTP Mode):**
  1. `POST /api/auth/forgot-password`: validates email, enforces 30s resend cooldown & sliding-window rate limits, generates a CSPRNG 6-digit OTP stored as an HMAC-SHA256 hash (`5`-minute expiry, max `5` attempts), and in `DEMO_OTP_MODE=true` returns the dev OTP banner with a notice that no real email was sent.
  2. `POST /api/auth/verify-otp`: validates the 6-digit OTP and issues a single-use `reset_token` (`10`-minute expiry).
  3. `POST /api/auth/reset-password`: sets the new `bcrypt` password hash, consumes `reset_token`, and increments `token_version` to invalidate all active sessions.
- **Production Requirements (Before Deployment):**
  - Replace JSON state files (`backend/runtime/state/auth_users.json`, `otp_challenges.json`) with database-backed storage (e.g., PostgreSQL / SQLite / Redis).
  - Set `APP_ENV=production`, `ENABLE_DEMO_AUTH=false`, `DEMO_OTP_MODE=false`, `AUTH_COOKIE_SECURE=true`, and provide a strong `AUTH_SECRET_KEY` environment variable.
  - Wire `SMTPEmailProvider` (or a transactional email provider) in `app/services/email_service.py` so OTP codes are never returned in API responses.
  - Never commit `.env`, `backend/runtime/`, or `.auth_secret` to Git.

## 6. Testing & Evaluation
Run the complete automated backend test suite (`test_api.py`, `test_milestone_7_2.py`, `test_milestone_7_3.py`) from `Beyond_Vision/backend/`:
```powershell
python -m unittest discover -s tests -v
```
Run the Phase 1 audio DSP, automatic `50/60 Hz` hum detection, and before/after WER benchmark:
```powershell
python tests/evaluate_phase1_audio.py
```
Run the Phase 2 blur detection, CLAHE/sharpening fidelity (`PSNR`/`SSIM`), and YOLOv11n detection benchmark:
```powershell
python tests/evaluate_phase2_vision.py
```
Run the Phase 3 printed RapidOCR evaluation, mixed-PDF FAISS citation check, and CPU TrOCR handwriting feasibility benchmark:
```powershell
python tests/evaluate_phase3_ocr.py
```

---

## 7. Local Demonstration Runbook (Prototype)

> **Important Prototype Scope:** Beyond Vision runs strictly as a **local internship prototype** on historical and prepared datasets (`Audio_Dataset`, `Images_Dataset`/`ppe_dataset`, `Video_Dataset`, `Document_Dataset`, `Sensor_Dataset`). It is **not** a production deployment and **not** connected to live cameras, live microphones, or live IoT hardware.

### 7.1 Prerequisites
1. Local FastAPI environment (`backend/.venv` or Python 3.11–3.13 with `requirements.txt`) and FFmpeg on `PATH`.
2. Sports YOLOv11n weights (`BeyondVision_video_trained/runs/detect/BeyondVision/sports_detection/weights/best.pt`) and experimental Lab PPE Epoch 15 checkpoint (`BeyondVision_video_trained/runs/detect/BeyondVision/ppe_detection/weights/best.pt`).
3. Trained Sensor Random Forest bundle (`IoT sensor/models/occupancy_rf.pkl`).
4. Cached local Hugging Face models (`BAAI/bge-small-en-v1.5`, `google/flan-t5-small`, `sentence-transformers/all-MiniLM-L6-v2`, `Systran/faster-whisper-small`).
5. Prebuilt MIT lecture index (`BeyondVision_video_trained/lecture_system/vector_db/lectures.index`) and base Text RAG FAISS index (`BeyondVision_Text_Trained/04_Outputs/Text_Module/`).

### 7.2 Start Local Servers
1. Start backend API (`127.0.0.1:8000`):
   ```powershell
   cd Beyond_Vision\backend
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Wait for `Text Intelligence FAISS + models pre-warmed.` in logs before running browser actions.
2. Start frontend (`http://localhost:5173`):
   ```powershell
   cd Beyond_Vision\BeyondVision_Frontend
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
3. Sign in at `/login` with the local demo account (`demo@beyondvision.ai` or `beyondvision`) and the local demo password supplied separately.

### 7.3 Recommended Demo Sequence & Prompts
1. **Overview & Global Search (`/dashboard`):** Confirm all 4 modalities, Sports + Lab PPE (Ep15) status cards, and search `"CO2 room occupancy"` (`Dataset Statistic`), `"OSHA laboratory"` (`Indexed Document`), `"Excel"` (`Transcript`), and `"python"` (`Transcript`).
2. **Video Intelligence — Lab PPE + OSHA (`/dashboard/video`):** Switch to **Lab PPE YOLOv11n (Epoch 15 Experimental)**, analyze a prepared `valid/` or `test/` frame, and note raw detections, advisory status (`Detected PPE` / `Possible PPE Concern` / `Uncertain / Insufficient Evidence`), `No Gloves` unseen-test caveat, and linked `OSHA 3404 Laboratory Safety Guidance` page citations. *(If `backend/runtime/state/video_analyses.json` is empty, running at least one PPE video/image analysis here is required to populate it before running Scenario S1.)*
3. **Cross-Modal Assistant (`/dashboard/assistant`):**
   - **S1 — Lab PPE + OSHA** (select `Video + Text`, click `"Lab PPE + OSHA"` chip; requires at least one Lab PPE analysis stored in `backend/runtime/state/video_analyses.json`):
     *Prompt:* `"Compare stored Lab PPE YOLO observations (gloves, lab coat, glasses, mask, shoes) with referenced OSHA 3404 laboratory safety guidance."`
     *Expected:* Advisory PPE status separate from `OSHA 3404 Laboratory Safety Guidance` (`p.<N>`) excerpts, explicit `Epoch 15` / `No Gloves` / `Shoes` / `Mask` caveats, and unsynchronized-source disclosure.
   - **S2 — Audio + Text** (select `Audio + Text`):
     *Prompt:* `"Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance."`
     *Expected:* Spoken excerpt from `Presentation_Audio [HH:MM:SS - HH:MM:SS]` + `OSHA 3404` page citation, labeled as distinct topics from separate unsynchronized recordings/documents.
   - **S3 — Sensor + Text** (select `Sensor + Text`):
     *Prompt:* `"Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 laboratory safety guidance."`
     *Expected:* Historical `Occupancy_Estimation.csv` statistics/anomaly timestamp (`2017-12-...` / `2018-01-...`) paired with `OSHA 3404` page guidance, explicitly identified as historical dataset data (not live hardware).
   - **S4 — Insufficient Premise Guard:**
     *Prompt:* `"How do you bake a chocolate souffle on Mars permafrost?"`
     *Expected:* `Insufficient` badge, zero fabricated citations, deterministic insufficiency statement.
4. **Analytics (`/dashboard/analytics`):** Review Sports YOLOv11n (`20 Epochs`) vs Lab PPE YOLOv11n (`Validation seq 019` vs `Held-out Test seq 001` vs `results.csv`) and highlight `No Gloves` (`0 unseen targets` / `N/A`) plus weak small-object / violation classes.

### 7.4 Mandatory Disclosure & Known Limits
- **Dataset Independence:** Audio recordings, MIT lecture videos, Sports/PPE image sequences, Text PDFs, and UCI Sensor readings originate from separate domains and timestamps; Cross-Modal AI never treats them as simultaneous same-room observations.
- **PPE Limits:** Experimental Epoch 15 checkpoint (`0.837` val / `0.805` test `mAP50` across 9/10 evaluated classes). `No Gloves` has `0` unseen validation/test targets (`N/A`); `Shoes` does not verify chemical/slip resistance; `Mask` does not verify respirator fit/certification.
- **Sensor & Settings:** Sensor telemetry is historical (`Occupancy_Estimation.csv`) plus an offline Random Forest replay preset. Values saved in `SettingsPage` (`whisper_model`, `yolo_confidence`, `video_frame_interval_s`, `text_top_k`) are persisted locally only and do not alter active inference defaults.

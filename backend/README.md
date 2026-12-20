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
uvicorn app.main:app --host 127.0.0.1 --port 8000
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
- **Demo Account:** Email `demo@beyondvision.ai` | Username `beyondvision` | Password `BeyondVision@123` (stored as a `bcrypt` hash, never in frontend code).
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
Run the automated backend integration tests from `Beyond_Vision/backend/`:
```powershell
python tests/test_api.py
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

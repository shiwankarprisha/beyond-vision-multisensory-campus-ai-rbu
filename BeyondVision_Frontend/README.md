# BeyondVision_Frontend — Multi-Sensory Campus AI Web Interface

React + TypeScript + Vite + Tailwind CSS + Framer Motion frontend for **Beyond Vision — Multi-Sensory Campus AI**.

## Tech Stack
- **Framework:** React 18, TypeScript, Vite 6
- **Styling & Animations:** Tailwind CSS v4, Framer Motion, Lucide React icons
- **Charts & Routing:** Recharts, React Router v6

## Pages & Modules
- **Animated Landing Page (`/`)**: Central animated AI core connected to Audio, Video, Text, and Sensor modality nodes
- **Overview Dashboard (`/dashboard`)**: Unified status, counts, model inventory, and recent activity
- **Audio Intelligence (`/dashboard/audio`)**: Upload, Whisper transcription, topic summaries, Q&A, and WER evaluation
- **Video Intelligence (`/dashboard/video`)**: Blur/exposure scoring + LAB CLAHE/unsharp image enhancement, **Sports YOLOv11n** detection (`best.pt`), experimental **Lab PPE YOLOv11n** detection (Epoch 15 advisory assessment + OSHA 3404 references), frame comparison gallery, and MIT lecture RAG
- **Text Intelligence (`/dashboard/text`)**: Document upload, **RapidOCR** printed OCR with editable review before FAISS indexing, NLP inspection, Map-Reduce summaries, and cross-document RAG
- **Sensor Intelligence (`/dashboard/sensor`)**: Dataset-based UCI room occupancy charts, evaluation metrics, anomalies, and manual predictor
- **Cross-Modal AI Assistant (`/dashboard/assistant`)**: Unified multi-modality Q&A across Audio, Video, Text, and Sensor sources
- **Analytics & Reports (`/dashboard/analytics`)**: Cross-module model benchmarks and evaluation reports
- **Settings (`/dashboard/settings`)**: Dark/Light theme toggle and locally persisted preference controls (*not wired to active module inference defaults*)

## Setup & Execution

1. **Install dependencies** (from inside `BeyondVision_Frontend/`):
   ```bash
   npm install
   ```

2. **Start the development server:**
   ```bash
   npm run dev
   ```
   The app starts at `http://localhost:5173` and proxies `/api` and `/media` requests to the FastAPI backend at `http://127.0.0.1:8000` (configured in `vite.config.ts`).

3. **Build for production:**
   ```bash
   npm run build
   ```

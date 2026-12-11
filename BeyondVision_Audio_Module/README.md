# Beyond Vision - Audio Module (Objective 1)

## 1. Project Overview

The **Beyond Vision Audio Module** is the audio intelligence component of the *Beyond Vision* multisensory campus AI system. Implemented in `audio_pipeline.py` and evaluated with `evaluate_wer.py`, the module accepts spoken-audio recordings, standardizes them for speech recognition, generates timestamped transcripts using OpenAI Whisper, produces topic keywords and summaries, supports timestamped question answering over transcripts, and evaluates transcription accuracy using Word Error Rate (WER).

---

## 2. Dataset Information

The raw dataset in `Audio_Dataset/` consists of **4 WAV recordings** organized across 4 subdirectories (total raw size ~197.2 MB / 188.1 MiB):

| Category | File | Channels | Sample Rate | Bit Depth | Raw Duration | File Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Interview | `Audio_Dataset/Interview/Interview_Audio.wav` | 1 (Mono) | 16,000 Hz | 16-bit | 130.7 s (~2.2 min) | 4.18 MB (3.99 MiB) |
| Meetings | `Audio_Dataset/Meetings/ES2008a.Mix-Headset.wav` | 1 (Mono) | 16,000 Hz | 16-bit | 1043.4 s (~17.4 min) | 33.39 MB (31.84 MiB) |
| Other Conversations *(excluded from GitHub)* | `Audio_Dataset/Other_Conversations/Banking_Conversation.WAV` | 2 (Stereo) | 22,050 Hz | 16-bit | 1697.2 s (~28.3 min) | 149.69 MB (142.75 MiB) |
| Project Presentation | `Audio_Dataset/Project_Presentation/Presentation_Audio.wav` | 1 (Mono) | 16,000 Hz | 16-bit | 312.1 s (~5.2 min) | 9.99 MB (9.53 MiB) |

> **Note on `Banking_Conversation.WAV`:** At 149.69 MB (142.75 MiB), `Audio_Dataset/Other_Conversations/Banking_Conversation.WAV` exceeds GitHub's 100 MiB regular file-size limit and is **excluded from the GitHub repository** (kept locally/externally). Its preprocessed 16 kHz mono WAV (`processed/audio_16k/Banking_Conversation.wav`), Whisper transcript, and extractive summary are included in `processed/`.

---

## 3. Audio Preprocessing

Audio preprocessing is handled by `standardize()` in `audio_pipeline.py`:

1. **Supported input formats:** `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`.
2. **Decoding and resampling:** Invokes `ffmpeg` to decode and convert audio to **mono (`-ac 1`)**, **16 kHz (`-ar 16000`)**, **16-bit signed PCM (`-sample_fmt s16`)** WAV.
3. **Optional noise reduction (`--denoise`):** Applies stationary noise reduction via `noisereduce.reduce_noise(..., stationary=True, prop_decrease=0.6)`.
4. **Silence trimming:** Removes leading and trailing silence using `librosa.effects.trim(y, top_db=30)`.
5. **Peak normalization:** Scales waveform amplitude to `0.95` peak (`y / peak * 0.95`) and writes 16-bit PCM WAV (`PCM_16`) to `processed/audio_16k/<stem>.wav`.

### Preprocessed Audio Outputs (`processed/audio_16k/`)

| Output File | Channels / Rate / Format | Processed Duration | File Size |
| :--- | :---: | :---: | :---: |
| `processed/audio_16k/Interview_Audio.wav` | Mono, 16 kHz, 16-bit PCM | 130.5 s | 4.18 MB (3.98 MiB) |
| `processed/audio_16k/ES2008a.Mix-Headset.wav` | Mono, 16 kHz, 16-bit PCM | 1041.0 s | 33.31 MB (31.77 MiB) |
| `processed/audio_16k/Banking_Conversation.wav` | Mono, 16 kHz, 16-bit PCM | 1696.7 s | 54.29 MB (51.78 MiB) |
| `processed/audio_16k/Presentation_Audio.wav` | Mono, 16 kHz, 16-bit PCM | 304.6 s | 9.75 MB (9.30 MiB) |

---

## 4. Whisper Speech-to-Text Implementation

Transcription is implemented in `transcribe()` in `audio_pipeline.py` using OpenAI Whisper (`openai-whisper`):

- Loads the pretrained Whisper model (`whisper.load_model(model_name)`, defaulting to `"small"`; supports `tiny`, `base`, `small`, `medium`, `large`).
- Runs `model.transcribe(..., language=language, verbose=False, condition_on_previous_text=False)` to help reduce repetition loops.
- Retains segment-level timestamps (`start`, `end` rounded to 2 decimal places) and non-empty `text` segments, along with detected `language`.
- Writes two transcript files per recording in `processed/transcripts/`:
  - `<stem>.json`: Structured JSON containing `language`, full concatenated `text`, and `segments` list.
  - `<stem>.txt`: Human-readable timestamped lines formatted as `[HH:MM:SS] <text>`.

### Generated Transcripts (`processed/transcripts/`)

All 4 provided transcripts were detected as English (`"en"`) using Whisper `small`:

| Recording | Language | Segments | Last Segment End | Word Count |
| :--- | :---: | :---: | :---: | :---: |
| `Interview_Audio` | `en` | 28 | 122.84 s | 336 |
| `Presentation_Audio` | `en` | 65 | 304.10 s | 835 |
| `ES2008a.Mix-Headset` | `en` | 211 | 1037.66 s | 2,101 |
| `Banking_Conversation` | `en` | 416 | 1698.50 s | 4,250 |

---

## 5. Transcript Cleaning, Summary Generation, and Question Answering

### Text Cleaning & Time Windowing
- `clean_text()` removes common speech fillers (`um`, `uh`, `erm`, `hmm`) and immediate consecutive repeated words (e.g., `"the the"` -> `"the"`).
- `make_windows()` groups consecutive transcript segments into ~5-minute (`window_s=300` seconds) topic blocks.

### Summary Generation (`processed/summaries/*.json`)
- **Extractive summarization (default):**
  - `top_keywords()` uses `scikit-learn`'s `TfidfVectorizer` (`ngram_range=(1, 2)`) with English stop words plus a custom `SPOKEN_STOP` filler-word list to extract the top 12 overall `main_topics` and top 6 `topics` per 5-minute window.
  - `key_sentences()` selects the top 2 sentences per window (sentences with at least 6 words) ranked by length-normalized TF-IDF score (`score / sqrt(word_count)`), preserving original sentence order.
- **Optional LLM summarization:** If `ANTHROPIC_API_KEY` is set and the `anthropic` package is installed, `llm()` calls `claude-sonnet-5-5` to generate an additional `llm_summary` field; otherwise it falls back to the extractive method. The saved JSON files in `processed/summaries/` contain extractive outputs (`main_topics` and `sections`).

### Timestamped Question Answering (`ask` command)
- `build_passages()` constructs overlapping passages of 3 consecutive transcript segments (`stride=1`).
- `answer()` scores passages using:
  - **Keyword similarity:** TF-IDF cosine similarity (`ngram_range=(1, 2)`).
  - **Semantic similarity (if `sentence-transformers` is available):** Cosine similarity using `sentence-transformers/all-MiniLM-L6-v2` embeddings, combined as `sem + 0.3 * kw` with a minimum threshold of `0.30` (falls back to keyword-only scoring if the embedding model is unavailable).
- Returns up to `top_k=3` non-overlapping timestamped excerpts (`[HH:MM:SS - HH:MM:SS]`), optionally synthesized by the Anthropic LLM if `ANTHROPIC_API_KEY` is configured.

---

## 6. Model Details

- **Automatic Speech Recognition (ASR):** Pretrained OpenAI Whisper (`small` used for the provided transcripts; CLI `--model` supports `tiny`, `base`, `small`, `medium`, `large`). No custom model weights are trained or stored in this folder; Whisper weights are downloaded at runtime by `openai-whisper`.
- **Semantic Retrieval (for Q&A):** `sentence-transformers/all-MiniLM-L6-v2` (downloaded at runtime if `sentence-transformers` is installed).
- **Optional LLM Summarization / Q&A:** Anthropic Claude (`claude-sonnet-5-5`), used only when `ANTHROPIC_API_KEY` is set.

---

## 7. WER Evaluation

Word Error Rate is evaluated using `evaluate_wer.py`:

$$\text{WER} = \frac{S + D + I}{N}$$

where $S$ = substitutions, $D$ = deletions, $I$ = insertions, and $N$ = total words in the reference transcript (`ref_words`), computed via word-level Levenshtein distance after lowercasing, converting hyphens to spaces, and stripping punctuation (while preserving decimals such as `8.6`, `'`, `$`, and `%`). Optional `--start` and `--end` flags filter transcript segments by start timestamp (in seconds).

### Recorded Results (`results/wer_results.txt`)

Evaluations were performed on the first 0–90 seconds of two recordings against reference transcripts in `refs/`:

| Audio | Time Window | Reference File | Ref Words | Hyp Words | S | D | I | WER | Approx. Accuracy |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Interview_Audio` | 0–90 s | `refs/Interview_Audio.txt` | 233 | 233 | 2 | 1 | 1 | `0.0172` (**1.7%**) | ~98% |
| `Presentation_Audio` | 0–90 s | `refs/Presentation_Audio.txt` | 277 | 277 | 0 | 0 | 0 | `0.0` (**0.0%**) | ~100% |

### Known Limitations
- Reference transcripts in `refs/` were created by correcting Whisper output.
- Only two 90-second segments (`Interview_Audio` and `Presentation_Audio`) were evaluated for WER.
- No speaker diarization / speaker separation is performed.

---

## 8. Technologies Used

Listed in `requirements_audio.txt` and `audio_pipeline.py`:
- **Python 3** (standard library: `argparse`, `json`, `os`, `re`, `subprocess`, `sys`, `pathlib`)
- **OpenAI Whisper** (`openai-whisper`) — Speech-to-text transcription
- **Librosa** (`librosa`) & **SoundFile** (`soundfile`) — Audio loading, silence trimming, WAV output
- **FFmpeg** (system binary required on `PATH`) — Audio decoding and 16 kHz mono resampling
- **NumPy** (`numpy`) — Numerical waveform and score arrays
- **scikit-learn** (`scikit-learn`) — TF-IDF vectorization and cosine similarity
- **Sentence Transformers** (`sentence-transformers`) — Semantic Q&A retrieval (`all-MiniLM-L6-v2`)
- **noisereduce** *(optional)* — Stationary noise reduction (`--denoise`)
- **anthropic** *(optional)* — LLM-based summary and Q&A synthesis (`ANTHROPIC_API_KEY`)

---

## 9. How to Run the Audio Pipeline

### Prerequisites
1. Install **FFmpeg** and ensure `ffmpeg` is available on your `PATH`.
2. Install Python dependencies from inside `BeyondVision_Audio_Module/`:
   ```bash
   pip install -r requirements_audio.txt
   ```
   Optional packages:
   ```bash
   pip install noisereduce   # required only if using --denoise
   pip install anthropic     # optional, for LLM summaries/answers with ANTHROPIC_API_KEY
   ```

### Commands
Run from inside `BeyondVision_Audio_Module/`:

- **Process a single audio file:**
  ```bash
  python audio_pipeline.py process Audio_Dataset/Interview/Interview_Audio.wav --model small
  ```
  Add `--denoise` to enable stationary noise reduction, `--language en` to force a language, or `--force` to regenerate existing outputs.

- **Batch-process the dataset folder:**
  ```bash
  python audio_pipeline.py batch Audio_Dataset/ --model small
  ```

- **Ask a question over a recording (timestamped Q&A):**
  ```bash
  python audio_pipeline.py ask Audio_Dataset/Project_Presentation/Presentation_Audio.wav "What is cyber bullying?"
  ```

- **Evaluate WER against a reference transcript:**
  ```bash
  python evaluate_wer.py processed/transcripts/Interview_Audio.json refs/Interview_Audio.txt --start 0 --end 90
  python evaluate_wer.py processed/transcripts/Presentation_Audio.json refs/Presentation_Audio.txt --start 0 --end 90
  ```

---

## 10. Folder Structure

```text
BeyondVision_Audio_Module/
├── README.md
├── audio_pipeline.py
├── evaluate_wer.py
├── requirements_audio.txt
├── Audio_Dataset/
│   ├── Interview/
│   │   └── Interview_Audio.wav
│   ├── Meetings/
│   │   └── ES2008a.Mix-Headset.wav
│   └── Project_Presentation/
│       └── Presentation_Audio.wav
├── processed/
│   ├── audio_16k/
│   │   ├── Banking_Conversation.wav
│   │   ├── ES2008a.Mix-Headset.wav
│   │   ├── Interview_Audio.wav
│   │   └── Presentation_Audio.wav
│   ├── transcripts/
│   │   ├── Banking_Conversation.json
│   │   ├── Banking_Conversation.txt
│   │   ├── ES2008a.Mix-Headset.json
│   │   ├── ES2008a.Mix-Headset.txt
│   │   ├── Interview_Audio.json
│   │   ├── Interview_Audio.txt
│   │   ├── Presentation_Audio.json
│   │   └── Presentation_Audio.txt
│   └── summaries/
│       ├── Banking_Conversation.json
│       ├── ES2008a.Mix-Headset.json
│       ├── Interview_Audio.json
│       └── Presentation_Audio.json
├── refs/
│   ├── Interview_Audio.txt
│   └── Presentation_Audio.txt
└── results/
    └── wer_results.txt
```

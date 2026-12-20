"""
Beyond Vision - Audio Module (Objective 1)

Features
  1. Accepts WAV / MP3 / M4A (and FLAC, OGG, AAC) recordings
  2. Preprocesses audio (mono, 16 kHz, normalise, trim silence, optional denoise)
  3. Speech-to-text with OpenAI Whisper (segment timestamps kept)
  4. Automatic summary (extractive by default, LLM if ANTHROPIC_API_KEY is set)
  5. Question answering over the transcript, with timestamps as references
  6. Key topics / key points per time window and for the whole recording

Install
  pip install openai-whisper librosa soundfile scikit-learn numpy
  pip install sentence-transformers   # semantic Q&A (recommended)
  pip install noisereduce      # optional, for --denoise
  pip install anthropic        # optional, for LLM summaries / answers
  + FFmpeg must be installed and on PATH

Usage
  python audio_pipeline.py process  path/to/lecture.mp3 [--model small] [--denoise]
  python audio_pipeline.py ask      path/to/lecture.mp3 "What is clustering?"
  python audio_pipeline.py batch    Audio_Dataset/            # every audio file in a folder
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

SUPPORTED = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
SR = 16000                      # Whisper's native sample rate

# Spoken-language filler that is not a "topic" (added to sklearn's English list)
SPOKEN_STOP = {
    "know", "just", "like", "don", "okay", "ok", "gonna", "wanna", "going", "said", "say",
    "sir", "yeah", "yes", "right", "well", "actually", "really", "thing", "things", "stuff",
    "got", "get", "want", "think", "mean", "let", "kind", "sort", "little", "bit", "lot",
    "good", "great", "thank", "thanks", "sure", "maybe", "probably", "basically", "try",
    "point", "need", "make", "come", "look", "talk", "tell", "didn", "doesn", "isn", "ll", "ve",
}


def stop_words() -> list:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return list(ENGLISH_STOP_WORDS | SPOKEN_STOP)
OUT_ROOT = Path("processed")
_ASR_CACHE: dict[str, object] = {}
_ASR_LOCK = threading.Lock()


def _rms_db(y: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-12))
    return round(20.0 * float(np.log10(max(rms, 1e-9))), 2)


def _tonal_prominence_db(
    y: np.ndarray,
    sr: int,
    f0: float,
) -> tuple[float, float]:
    """Return (narrowband prominence dB over local shoulders, peak-to-mean spectrum dB)."""
    from scipy.signal import welch

    if len(y) < 4096:
        return 0.0, -120.0
    nperseg = min(16384, len(y))
    freqs, psd = welch(
        y.astype(np.float64),
        fs=sr,
        nperseg=nperseg,
        noverlap=nperseg // 2,
    )
    peak_mask = (freqs >= f0 - 1.5) & (freqs <= f0 + 1.5)
    sh_mask = ((freqs >= f0 - 12.0) & (freqs <= f0 - 4.0)) | (
        (freqs >= f0 + 4.0) & (freqs <= f0 + 12.0)
    )
    if not np.any(peak_mask) or not np.any(sh_mask):
        return 0.0, -120.0
    peak = float(np.max(psd[peak_mask]))
    med = float(np.median(psd[sh_mask]))
    total = float(np.mean(psd) + 1e-18)
    prom_db = 10.0 * float(np.log10((peak + 1e-18) / (med + 1e-18)))
    rel_db = 10.0 * float(np.log10((peak + 1e-18) / total))
    return round(prom_db, 2), round(rel_db, 2)


def detect_mains_hum(y: np.ndarray, sr: int = SR) -> int | None:
    """Conservatively detect persistent 50 Hz or 60 Hz tonal mains hum before filtering.

    Requires both >=14 dB narrowband prominence above neighboring frequencies and >=6 dB
    above mean PSD so natural vocal fundamentals in clean speech are never clipped.
    """
    best_freq: int | None = None
    best_prom = 0.0
    for cand in (50, 60):
        prom_db, rel_db = _tonal_prominence_db(y, sr, float(cand))
        if prom_db >= 14.0 and rel_db >= 6.0 and prom_db > best_prom:
            best_prom = prom_db
            best_freq = cand
    return best_freq


def apply_audio_filters(
    y: np.ndarray,
    sr: int = SR,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
) -> tuple[np.ndarray, list[str]]:
    """Apply configurable DSP filters (high-pass, auto/manual 50/60 Hz hum notch, optional denoise)."""
    from scipy.signal import butter, iirnotch, filtfilt, sosfiltfilt

    out = np.asarray(y, dtype=np.float32)
    applied: list[str] = []
    if out.size < 32:
        return out, applied

    # Detect genuine tonal hum on the raw signal BEFORE high-pass attenuation
    hum_str = str(hum_freq_hz).strip().lower() if hum_freq_hz is not None else "0"
    auto_mode = hum_str == "auto"
    if auto_mode:
        detected_hum = detect_mains_hum(out, sr)
        harmonic_checks: dict[int, bool] = {}
        if detected_hum in (50, 60):
            for mult in (2, 3):
                h_prom, h_rel = _tonal_prominence_db(out, sr, float(detected_hum * mult))
                harmonic_checks[mult] = h_prom >= 10.0 and h_rel >= 4.0
        hum_target = detected_hum
    elif hum_str in ("50", "60"):
        hum_target = int(hum_str)
        harmonic_checks = {2: True, 3: True}
    else:
        hum_target = None
        harmonic_checks = {}

    # 1. Sub-vocal / HVAC / mic handling rumble high-pass filter
    if highpass_hz and 20 <= int(highpass_hz) < sr // 2 - 100:
        sos = butter(4, int(highpass_hz), btype="highpass", fs=sr, output="sos")
        if out.size > 32:
            out = sosfiltfilt(sos, out).astype(np.float32)
            applied.append(f"highpass_{int(highpass_hz)}Hz")

    # 2. Electrical mains buzz / hum notch filter (detected automatically or requested manually)
    if hum_target in (50, 60):
        base = float(hum_target)
        notched_harmonics = False
        for mult, q in ((1, 35.0), (2, 40.0), (3, 45.0)):
            if mult > 1 and not harmonic_checks.get(mult, False):
                continue
            freq = base * mult
            if freq < (sr / 2.0) - 50.0 and out.size > 32:
                b, a = iirnotch(w0=freq, Q=q, fs=sr)
                out = filtfilt(b, a, out).astype(np.float32)
                if mult > 1:
                    notched_harmonics = True
        prefix = "auto_" if auto_mode else ""
        suffix = "_harmonics" if notched_harmonics else ""
        applied.append(f"{prefix}notch_{hum_target}Hz{suffix}")
    elif auto_mode:
        applied.append("hum_auto_none")

    # 3. Optional gentle / adaptive spectral gating noise reduction
    mode = (denoise_mode or "off").strip().lower()
    if mode in ("light", "adaptive"):
        if importlib.util.find_spec("noisereduce") is None:
            raise ImportError(
                "Noise reduction requested but 'noisereduce' is not installed."
            )
        import noisereduce as nr

        is_stationary = mode == "light"
        prop_dec = 0.55 if is_stationary else 0.70
        out = nr.reduce_noise(
            y=out,
            sr=sr,
            stationary=is_stationary,
            prop_decrease=prop_dec,
        ).astype(np.float32)
        applied.append(f"noisereduce_{mode}")

    return out, applied


# ----------------------------------------------------------------------------
# 1. Preprocessing
# ----------------------------------------------------------------------------
def standardize(
    src: Path,
    dst: Path,
    denoise: bool = False,
    trim_db: int = 30,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
) -> dict:
    """Any supported format -> mono / 16 kHz / 16-bit WAV with configurable cleanup filters."""
    import librosa
    import soundfile as sf

    ext = src.suffix.lower()
    if ext not in SUPPORTED and ext not in {".mp4", ".mov", ".avi"}:
        raise ValueError(f"Unsupported format: {src.suffix}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Backwards compatibility: denoise=True activates gentle stationary denoising
    eff_denoise = (denoise_mode or "off").strip().lower()
    if denoise and eff_denoise == "off":
        eff_denoise = "light"

    # FFmpeg decodes/resamples any audio or video container without touching the original file
    tmp = dst.with_suffix(".tmp.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn",
         "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(tmp)],
        check=True,
    )
    y, _ = librosa.load(tmp, sr=SR, mono=True)
    tmp.unlink(missing_ok=True)
    original_len = len(y) / SR
    rms_before = _rms_db(y)
    hum_detected = detect_mains_hum(y, SR)

    y, filters_applied = apply_audio_filters(
        y,
        sr=SR,
        highpass_hz=highpass_hz,
        hum_freq_hz=hum_freq_hz,
        denoise_mode=eff_denoise,
    )

    if trim_db and trim_db > 0 and len(y) > 0:
        y_trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
        if len(y_trimmed) > int(SR * 0.25):
            y = y_trimmed
            filters_applied.append(f"trim_{trim_db}dB")

    peak = float(np.max(np.abs(y))) if len(y) else 1.0
    if peak > 1e-6:
        y = (y / peak * 0.95).astype(np.float32)
    rms_after = _rms_db(y)
    sf.write(dst, y, SR, subtype="PCM_16")

    return {
        "source": str(src),
        "clean": str(dst),
        "sample_rate": SR,
        "duration_before_s": round(original_len, 1),
        "duration_after_s": round(len(y) / SR, 1),
        "rms_db_before": rms_before,
        "rms_db_after": rms_after,
        "highpass_hz": highpass_hz,
        "hum_freq_hz": hum_freq_hz,
        "hum_detected_hz": hum_detected,
        "denoise_mode": eff_denoise,
        "filters_applied": filters_applied,
    }


def _get_faster_whisper(model_name: str):
    key = f"fw:{model_name}:cpu:int8"
    with _ASR_LOCK:
        if key not in _ASR_CACHE:
            from faster_whisper import WhisperModel
            _ASR_CACHE[key] = WhisperModel(model_name, device="cpu", compute_type="int8")
        return _ASR_CACHE[key]


def _load_pcm16k(wav: Path) -> np.ndarray:
    """Decode audio into 16 kHz mono float32 array without relying on PyAV open(metadata_errors=...)."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        if sr == SR:
            return np.asarray(data, dtype=np.float32)
    except Exception:
        pass

    import tempfile
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-vn",
             "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(tmp_path)],
            check=True,
        )
        data, _ = sf.read(str(tmp_path), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32)
    finally:
        tmp_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------
# 2. Speech-to-text
# ----------------------------------------------------------------------------
def transcribe(
    wav: Path,
    model_name: str = "small",
    language: str | None = None,
    vad_filter: bool = True,
    engine: str = "auto",
) -> dict:
    has_fw = importlib.util.find_spec("faster_whisper") is not None
    has_oai = importlib.util.find_spec("whisper") is not None

    use_fw = (engine == "faster_whisper") or (engine == "auto" and has_fw)
    if use_fw:
        if not has_fw:
            raise ImportError("faster-whisper is not installed.")
        model = _get_faster_whisper(model_name)
        audio_arr = _load_pcm16k(Path(wav))
        fw_kwargs = {
            "language": language,
            "vad_filter": bool(vad_filter),
            "condition_on_previous_text": False,
        }
        if vad_filter:
            fw_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
        segments_iter, info = model.transcribe(audio_arr, **fw_kwargs)
        segs = [
            {
                "start": round(float(s.start), 2),
                "end": round(float(s.end), 2),
                "text": s.text.strip(),
            }
            for s in segments_iter
            if s.text.strip()
        ]
        return {
            "language": getattr(info, "language", language) or "en",
            "engine": "faster-whisper-int8",
            "vad_filter": bool(vad_filter),
            "text": " ".join(s["text"] for s in segs),
            "segments": segs,
        }

    if not has_oai:
        raise ImportError("Neither 'faster-whisper' nor 'openai-whisper' is installed.")
    import whisper
    model = whisper.load_model(model_name)
    res = model.transcribe(
        str(wav),
        language=language,
        verbose=False,
        condition_on_previous_text=False,
    )
    segs = [
        {"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip()}
        for s in res["segments"]
        if s["text"].strip()
    ]
    return {
        "language": res.get("language"),
        "engine": "openai-whisper",
        "vad_filter": False,
        "text": " ".join(s["text"] for s in segs),
        "segments": segs,
    }


def clean_text(t: str) -> str:
    t = re.sub(r"\b(um+|uh+|erm+|hmm+)\b[,.]?", "", t, flags=re.I)
    t = re.sub(r"\b(\w+)( \1\b)+", r"\1", t, flags=re.I)         # "the the" -> "the"
    return re.sub(r"\s+", " ", t).strip()


def fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# ----------------------------------------------------------------------------
# 3. Windows, topics, summary
# ----------------------------------------------------------------------------
def make_windows(segments: list, window_s: int = 300) -> list:
    """Group segments into ~5-minute blocks (topic units)."""
    wins, cur, start = [], [], None
    for s in segments:
        if start is None:
            start = s["start"]
        cur.append(s)
        if s["end"] - start >= window_s:
            wins.append({"start": start, "end": s["end"], "segments": cur})
            cur, start = [], None
    if cur:
        wins.append({"start": cur[0]["start"], "end": cur[-1]["end"], "segments": cur})
    for w in wins:
        w["text"] = clean_text(" ".join(s["text"] for s in w["segments"]))
    return wins


def split_sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 6]


def top_keywords(docs: list, k: int = 8) -> list:
    """TF-IDF keywords/keyphrases (1-2 words) for each document."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words=stop_words(), ngram_range=(1, 2),
                          min_df=1, max_df=0.9 if len(docs) > 2 else 1.0,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    out = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        out.append([terms[j] for j in row.argsort()[::-1][:k] if row[j] > 0])
    return out


def key_sentences(text: str, n: int = 3) -> list:
    """Extractive summary: highest TF-IDF-weighted sentences, kept in original order."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    sents = split_sentences(text)
    if len(sents) <= n:
        return sents
    vec = TfidfVectorizer(stop_words=stop_words())
    try:
        X = vec.fit_transform(sents)
    except ValueError:
        return sents[:n]
    scores = np.asarray(X.sum(axis=1)).ravel() / np.array([len(s.split()) ** 0.5 for s in sents])
    idx = sorted(scores.argsort()[::-1][:n])
    return [sents[i] for i in idx]


def llm(prompt: str, max_tokens: int = 900) -> str | None:
    """Optional: use Claude if ANTHROPIC_API_KEY is set. Returns None otherwise."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model="claude-sonnet-5-5", max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    except Exception as e:                                   # fall back silently
        print(f"[LLM unavailable, using extractive method: {e}]", file=sys.stderr)
        return None


def summarize(transcript: dict, window_s: int = 300) -> dict:
    wins = make_windows(transcript["segments"], window_s)
    kws = top_keywords([w["text"] for w in wins], k=6)
    sections = []
    for w, kw in zip(wins, kws):
        sections.append({"time": f"{fmt_time(w['start'])} - {fmt_time(w['end'])}",
                         "topics": kw, "key_points": key_sentences(w["text"], 2)})

    overall_kw = top_keywords([clean_text(transcript["text"])], k=12)[0]
    result = {"main_topics": overall_kw, "sections": sections}

    full = llm("Below is a timestamped transcript of a lecture or meeting. Write (1) a short "
               "summary, (2) the main topics, (3) key points as bullets, (4) any action items "
               "or decisions. Use only the transcript.\n\n"
               + "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in transcript["segments"])[:120000])
    if full:
        result["llm_summary"] = full
    return result


# ----------------------------------------------------------------------------
# 4. Question answering with timestamps (semantic search + keyword search)
# ----------------------------------------------------------------------------
_EMB = {"model": None, "tried": False}


def embedder():
    """Sentence-embedding model (meaning-based search). None if not installed/downloadable."""
    if not _EMB["tried"]:
        _EMB["tried"] = True
        try:
            from sentence_transformers import SentenceTransformer
            _EMB["model"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        except Exception as e:
            print(f"[semantic search unavailable, using keyword search only: {e}]", file=sys.stderr)
    return _EMB["model"]


def build_passages(segments: list, size: int = 3, stride: int = 1) -> list:
    """Short sliding windows of consecutive segments = retrievable passages (~15-25 s)."""
    out = []
    for i in range(0, max(1, len(segments) - size + 1), stride):
        chunk = segments[i:i + size]
        if chunk:
            out.append({"start": chunk[0]["start"], "end": chunk[-1]["end"],
                        "text": " ".join(c["text"] for c in chunk)})
    return out


def answer(transcript: dict, question: str, top_k: int = 3) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    passages = build_passages(transcript["segments"])
    texts = [p["text"] for p in passages]

    # keyword score (exact word overlap)
    vec = TfidfVectorizer(stop_words=stop_words(), ngram_range=(1, 2))
    P = vec.fit_transform(texts)
    kw = cosine_similarity(vec.transform([question]), P).ravel()

    # meaning score (embeddings) - understands "educational background" ~ "bachelors degree"
    model = embedder()
    if model is not None:
        E = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        q = model.encode([question], normalize_embeddings=True)[0]
        sem = E @ q
        scores, min_score = sem + 0.3 * kw, 0.30
    else:
        scores, min_score = kw, 0.0

    # best passages, skipping ones that overlap an already chosen passage
    hits = []
    for i in scores.argsort()[::-1]:
        if scores[i] <= min_score:
            break
        p = passages[i]
        if any(p["start"] < h["_end"] and p["end"] > h["_start"] for h in hits):
            continue
        hits.append({"_start": p["start"], "_end": p["end"],
                     "time": f"{fmt_time(p['start'])} - {fmt_time(p['end'])}",
                     "score": round(float(scores[i]), 3), "text": p["text"]})
        if len(hits) == top_k:
            break

    if not hits:
        return {"answer": "I could not find this topic in the recording.", "sources": []}
    for h in hits:
        h.pop("_start"), h.pop("_end")

    ans = llm("Answer the question using ONLY the transcript excerpts. Cite timestamps. "
              "If the answer is not there, say so.\n\nQuestion: " + question + "\n\n"
              + "\n\n".join(f"[{h['time']}] {h['text']}" for h in hits))
    if not ans:
        ans = "Most relevant parts of the recording:\n" + "\n".join(
            f"[{h['time']}] {h['text']}" for h in hits)
    return {"answer": ans, "sources": hits}


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def process_file(
    path: Path,
    model="small",
    denoise=False,
    language=None,
    force=False,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
    vad_filter: bool = True,
) -> dict:
    stem = path.stem
    clean = OUT_ROOT / "audio_16k" / f"{stem}.wav"
    tjson = OUT_ROOT / "transcripts" / f"{stem}.json"

    info = {}
    if force or not clean.exists():
        info = standardize(
            path,
            clean,
            denoise=denoise,
            highpass_hz=highpass_hz,
            hum_freq_hz=hum_freq_hz,
            denoise_mode=denoise_mode,
        )
        print(f"[1/3] cleaned  {path.name}: {info['duration_before_s']}s -> {info['duration_after_s']}s ({info['filters_applied']})")

    if force or not tjson.exists():
        print(f"[2/3] transcribing with Whisper '{model}' (this is the slow step)...")
        tr = transcribe(clean, model, language, vad_filter=vad_filter)
        tjson.parent.mkdir(parents=True, exist_ok=True)
        tjson.write_text(json.dumps(tr, indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT_ROOT / "transcripts" / f"{stem}.txt").write_text(
            "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in tr["segments"]),
            encoding="utf-8")
    tr = json.loads(tjson.read_text(encoding="utf-8"))

    print("[3/3] summarising...")
    summ = summarize(tr)
    sdir = OUT_ROOT / "summaries"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{stem}.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"preprocess": info, "transcript": tr, "summary": summ}


def print_summary(summ: dict):
    print("\nMAIN TOPICS:", ", ".join(summ["main_topics"]))
    if "llm_summary" in summ:
        print("\n" + summ["llm_summary"])
    for s in summ["sections"]:
        print(f"\n[{s['time']}]  topics: {', '.join(s['topics'])}")
        for p in s["key_points"]:
            print("  -", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["process", "ask", "batch"])
    ap.add_argument("path")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--model", default="small", help="tiny/base/small/medium/large")
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--denoise-mode", default="off", choices=["off", "light", "adaptive"])
    ap.add_argument("--highpass", type=int, default=85)
    ap.add_argument("--hum-freq", default="auto", choices=["auto", "0", "50", "60"])
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--language", default=None)
    ap.add_argument("--force", action="store_true", help="redo even if outputs exist")
    a = ap.parse_args()
    p = Path(a.path)
    hum_val: int | str | None = "auto" if a.hum_freq == "auto" else (None if a.hum_freq == "0" else int(a.hum_freq))

    if a.cmd == "batch":
        for f in sorted(p.rglob("*")):
            if f.suffix.lower() in SUPPORTED and "__MACOSX" not in f.parts:
                print(f"\n=== {f} ===")
                process_file(
                    f, a.model, a.denoise, a.language, a.force,
                    highpass_hz=a.highpass, hum_freq_hz=hum_val,
                    denoise_mode=a.denoise_mode, vad_filter=not a.no_vad,
                )
        return

    res = process_file(
        p, a.model, a.denoise, a.language, a.force,
        highpass_hz=a.highpass, hum_freq_hz=hum_val,
        denoise_mode=a.denoise_mode, vad_filter=not a.no_vad,
    )
    if a.cmd == "process":
        print_summary(res["summary"])
    else:
        if not a.question:
            sys.exit("Provide a question.")
        out = answer(res["transcript"], a.question)
        print("\n" + out["answer"])


if __name__ == "__main__":
    main()

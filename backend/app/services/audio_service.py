"""Audio Intelligence service wrapping BeyondVision_Audio_Module."""

from __future__ import annotations

import importlib.util
import json
import mimetypes
import re
import shutil
import sys
import wave
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException, UploadFile

from app.core.config import (
    AUDIO_MODULE_DIR,
    AUDIO_PROCESSED_DIR,
    AUDIO_UPLOAD_DIR,
)
from app.core.state import log_activity
from app.utils.file_validation import save_validated_upload

if str(AUDIO_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIO_MODULE_DIR))

SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}


def _wav_duration(path: Path) -> float | None:
    if not path.exists() or path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            return round(frames / float(rate), 1) if rate else None
    except Exception:
        return None


def _fmt_time(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _find_transcript_path(stem: str) -> Path | None:
    rt = AUDIO_PROCESSED_DIR / "transcripts" / f"{stem}.json"
    if rt.exists():
        return rt
    base = AUDIO_MODULE_DIR / "processed" / "transcripts" / f"{stem}.json"
    return base if base.exists() else None


def _find_transcript_txt_path(stem: str) -> Path | None:
    rt = AUDIO_PROCESSED_DIR / "transcripts" / f"{stem}.txt"
    if rt.exists():
        return rt
    base = AUDIO_MODULE_DIR / "processed" / "transcripts" / f"{stem}.txt"
    return base if base.exists() else None


def _find_summary_path(stem: str) -> Path | None:
    rt = AUDIO_PROCESSED_DIR / "summaries" / f"{stem}.json"
    if rt.exists():
        return rt
    base = AUDIO_MODULE_DIR / "processed" / "summaries" / f"{stem}.json"
    return base if base.exists() else None


def _find_preprocessed_wav(stem: str) -> Path | None:
    rt = AUDIO_PROCESSED_DIR / "audio_16k" / f"{stem}.wav"
    if rt.exists():
        return rt
    base = AUDIO_MODULE_DIR / "processed" / "audio_16k" / f"{stem}.wav"
    return base if base.exists() else None


def _discover_recordings() -> list[dict[str, Any]]:
    """Collect raw dataset files, pre-processed stems, and runtime uploads."""
    by_stem: dict[str, dict[str, Any]] = {}

    raw_root = AUDIO_MODULE_DIR / "Audio_Dataset"
    if raw_root.exists():
        for p in sorted(raw_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                stem = p.stem
                by_stem[stem] = {
                    "id": stem,
                    "filename": p.name,
                    "category": p.parent.name,
                    "raw_path": p,
                    "raw_size_bytes": p.stat().st_size,
                }

    # Include stems only present in processed/ (e.g. Banking_Conversation)
    proc_audio_dir = AUDIO_MODULE_DIR / "processed" / "audio_16k"
    if proc_audio_dir.exists():
        for p in sorted(proc_audio_dir.glob("*.wav")):
            stem = p.stem
            if stem not in by_stem:
                by_stem[stem] = {
                    "id": stem,
                    "filename": p.name,
                    "category": "Processed_Dataset",
                    "raw_path": p,
                    "raw_size_bytes": p.stat().st_size,
                }

    # Include runtime uploads
    for p in sorted(AUDIO_UPLOAD_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
            stem = p.stem
            by_stem[stem] = {
                "id": stem,
                "filename": p.name,
                "category": "Uploaded",
                "raw_path": p,
                "raw_size_bytes": p.stat().st_size,
            }

    recordings: list[dict[str, Any]] = []
    for stem, info in by_stem.items():
        clean_wav = _find_preprocessed_wav(stem)
        t_path = _find_transcript_path(stem)
        s_path = _find_summary_path(stem)
        ref_path = AUDIO_MODULE_DIR / "refs" / f"{stem}.txt"

        duration_s = _wav_duration(clean_wav) if clean_wav else _wav_duration(info["raw_path"])
        word_count = None
        language = None
        if t_path:
            try:
                tr = json.loads(t_path.read_text(encoding="utf-8"))
                word_count = len((tr.get("text") or "").split())
                language = tr.get("language")
                if duration_s is None and tr.get("segments"):
                    duration_s = round(float(tr["segments"][-1]["end"]), 1)
            except Exception:
                pass

        recordings.append(
            {
                "id": stem,
                "filename": info["filename"],
                "category": info["category"],
                "preprocessed": clean_wav is not None,
                "has_transcript": t_path is not None,
                "has_summary": s_path is not None,
                "has_reference": ref_path.exists(),
                "raw_size_bytes": info["raw_size_bytes"],
                "duration_s": duration_s,
                "word_count": word_count,
                "language": language,
            }
        )
    return recordings


def _parse_wer_results() -> list[dict[str, Any]]:
    wer_file = AUDIO_MODULE_DIR / "results" / "wer_results.txt"
    if not wer_file.exists():
        return []
    raw = wer_file.read_text(encoding="utf-8")
    blocks = [b.strip() for b in raw.split("-----") if b.strip()]
    known_ids = ["Interview_Audio", "Presentation_Audio"]
    parsed: list[dict[str, Any]] = []
    for idx, blk in enumerate(blocks):
        m = re.search(r"\{[\s\S]*?\}", blk)
        if not m:
            continue
        try:
            d = json.loads(m.group(0))
            wer_val = float(d.get("WER", 0.0))
            wer_pct = round(wer_val * 100.0, 1)
            parsed.append(
                {
                    "id": known_ids[idx] if idx < len(known_ids) else f"Recording_{idx + 1}",
                    "window": "0s – 90s",
                    "wer_percent": wer_pct,
                    "accuracy_percent": round(100.0 - wer_pct, 1),
                    "ref_words": int(d.get("ref_words", 0)),
                    "substitutions": int(d.get("substitutions", 0)),
                    "deletions": int(d.get("deletions", 0)),
                    "insertions": int(d.get("insertions", 0)),
                }
            )
        except Exception:
            continue
    return parsed


def _find_preprocess_meta_path(stem: str) -> Path | None:
    p = AUDIO_PROCESSED_DIR / "meta" / f"{stem}.json"
    return p if p.exists() else None


def _safe_validate_stem(stem: str) -> str:
    clean = (stem or "").strip()
    if not clean or not re.fullmatch(r"[A-Za-z0-9_.\-]+", clean) or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid audio identifier.")
    return clean


def _find_source_audio_safe(stem: str) -> Path | None:
    safe_stem = _safe_validate_stem(stem)
    for p in AUDIO_UPLOAD_DIR.iterdir():
        if p.is_file() and p.stem == safe_stem and p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
            return p
    raw_root = AUDIO_MODULE_DIR / "Audio_Dataset"
    if raw_root.exists():
        for p in raw_root.rglob("*"):
            if p.is_file() and p.stem == safe_stem and p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                return p
    return None


def get_audio_media_path(stem: str, kind: Literal["raw", "processed"] = "raw") -> tuple[Path, str]:
    """Safely resolve raw or processed audio path for authenticated playback without traversal."""
    safe_stem = _safe_validate_stem(stem)
    processed_roots = [
        (AUDIO_PROCESSED_DIR / "audio_16k").resolve(),
        (AUDIO_MODULE_DIR / "processed" / "audio_16k").resolve(),
    ]
    raw_roots = [
        AUDIO_UPLOAD_DIR.resolve(),
        (AUDIO_MODULE_DIR / "Audio_Dataset").resolve(),
        *processed_roots,
    ]
    if kind == "processed":
        allowed_roots = processed_roots
        candidate = _find_preprocessed_wav(safe_stem)
        if not candidate:
            raise HTTPException(
                status_code=404,
                detail=f"Preprocessed audio not found for '{safe_stem}'.",
            )
    else:
        allowed_roots = raw_roots
        candidate = _find_source_audio_safe(safe_stem) or _find_preprocessed_wav(safe_stem)
        if not candidate:
            raise HTTPException(
                status_code=404,
                detail=f"Original audio not found for '{safe_stem}'.",
            )

    resolved = candidate.resolve()
    if (
        not resolved.is_file()
        or resolved.suffix.lower() not in SUPPORTED_AUDIO_EXTS
        or not any(resolved.is_relative_to(root) for root in allowed_roots)
    ):
        raise HTTPException(status_code=403, detail="Access to requested file path is denied.")

    mime, _ = mimetypes.guess_type(str(resolved))
    return resolved, (mime or "audio/wav")


def get_overview() -> dict[str, Any]:
    recs = _discover_recordings()
    proc_wavs = sum(1 for r in recs if r["preprocessed"])
    transcripts = sum(1 for r in recs if r["has_transcript"])
    summaries = sum(1 for r in recs if r["has_summary"])
    has_fw = importlib.util.find_spec("faster_whisper") is not None
    has_oai = importlib.util.find_spec("whisper") is not None
    return {
        "models": {
            "whisper_installed": has_fw or has_oai,
            "faster_whisper_installed": has_fw,
            "librosa_installed": importlib.util.find_spec("librosa") is not None,
            "noisereduce_installed": importlib.util.find_spec("noisereduce") is not None,
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
        },
        "counts": {
            "total_audio_files": len(recs),
            "raw_audio_files": len(recs),
            "processed_audio_files": proc_wavs,
            "transcripts": transcripts,
            "summaries": summaries,
        },
        "recordings": recs,
        "wer_evaluations": _parse_wer_results(),
    }


def get_recording_detail(stem: str) -> dict[str, Any]:
    safe_stem = _safe_validate_stem(stem)
    recs = {r["id"]: r for r in _discover_recordings()}
    if safe_stem not in recs:
        raise HTTPException(status_code=404, detail=f"Audio recording '{safe_stem}' not found.")

    t_path = _find_transcript_path(safe_stem)
    s_path = _find_summary_path(safe_stem)
    m_path = _find_preprocess_meta_path(safe_stem)
    ref_path = AUDIO_MODULE_DIR / "refs" / f"{safe_stem}.txt"

    transcript = json.loads(t_path.read_text(encoding="utf-8")) if t_path else None
    summary = json.loads(s_path.read_text(encoding="utf-8")) if s_path else None
    preprocess_info = json.loads(m_path.read_text(encoding="utf-8")) if m_path else None
    ref_text = ref_path.read_text(encoding="utf-8") if ref_path.exists() else None

    raw_src = _find_source_audio_safe(safe_stem)
    proc_wav = _find_preprocessed_wav(safe_stem)

    return {
        "recording": recs[safe_stem],
        "transcript": transcript,
        "summary": summary,
        "preprocess_info": preprocess_info,
        "raw_media_url": f"/api/audio/media/{safe_stem}?kind=raw" if raw_src else None,
        "processed_media_url": f"/api/audio/media/{safe_stem}?kind=processed" if proc_wav else None,
        "reference_text": ref_text,
    }


async def handle_upload(upload: UploadFile) -> dict[str, Any]:
    dest, size = await save_validated_upload(
        upload,
        dest_dir=AUDIO_UPLOAD_DIR,
        allowed_extensions=SUPPORTED_AUDIO_EXTS,
    )
    dur = _wav_duration(dest)
    log_activity("audio", "upload", f"Uploaded {dest.name} ({size} bytes)")
    return {
        "id": dest.stem,
        "filename": dest.name,
        "size_bytes": size,
        "duration_s": dur,
    }


def _find_source_audio(stem: str) -> Path:
    for p in AUDIO_UPLOAD_DIR.iterdir():
        if p.is_file() and p.stem == stem:
            return p
    raw_root = AUDIO_MODULE_DIR / "Audio_Dataset"
    if raw_root.exists():
        for p in raw_root.rglob("*"):
            if p.is_file() and p.stem == stem and p.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                return p
    clean = _find_preprocessed_wav(stem)
    if clean:
        return clean
    raise HTTPException(status_code=404, detail=f"Source audio for '{stem}' not found.")


def process_recording(
    stem: str,
    model_name: str = "small",
    denoise: bool = False,
    steps: list[str] | None = None,
    force: bool = True,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
    vad_filter: bool = True,
) -> dict[str, Any]:
    import audio_pipeline

    safe_stem = _safe_validate_stem(stem)
    steps = steps or ["preprocess", "transcribe", "summarize"]
    # Point runtime outputs to backend/runtime/audio_processed so original datasets stay untouched
    audio_pipeline.OUT_ROOT = AUDIO_PROCESSED_DIR

    eff_denoise = (denoise_mode or "off").strip().lower()
    if denoise and eff_denoise == "off":
        eff_denoise = "light"

    src = _find_source_audio(safe_stem)
    clean_dst = AUDIO_PROCESSED_DIR / "audio_16k" / f"{safe_stem}.wav"
    meta_dst = AUDIO_PROCESSED_DIR / "meta" / f"{safe_stem}.json"
    t_json_dst = AUDIO_PROCESSED_DIR / "transcripts" / f"{safe_stem}.json"
    t_txt_dst = AUDIO_PROCESSED_DIR / "transcripts" / f"{safe_stem}.txt"
    s_json_dst = AUDIO_PROCESSED_DIR / "summaries" / f"{safe_stem}.json"

    preprocess_info: dict[str, Any] | None = None

    if "preprocess" in steps:
        if importlib.util.find_spec("librosa") is None or importlib.util.find_spec("soundfile") is None:
            raise HTTPException(
                status_code=503,
                detail="Audio preprocessing requires 'librosa' and 'soundfile'.",
            )
        if eff_denoise in ("light", "adaptive") and importlib.util.find_spec("noisereduce") is None:
            raise HTTPException(
                status_code=503,
                detail="Noise reduction mode requires 'noisereduce'.",
            )
        if shutil.which("ffmpeg") is None:
            raise HTTPException(status_code=503, detail="FFmpeg executable not found on PATH.")
        hum_val: int | str | None = (
            "auto"
            if str(hum_freq_hz).strip().lower() == "auto"
            else (None if not hum_freq_hz else int(hum_freq_hz))
        )
        preprocess_info = audio_pipeline.standardize(
            src,
            clean_dst,
            denoise=denoise,
            highpass_hz=highpass_hz,
            hum_freq_hz=hum_val,
            denoise_mode=eff_denoise,
        )
        meta_dst.parent.mkdir(parents=True, exist_ok=True)
        meta_dst.write_text(json.dumps(preprocess_info, indent=2), encoding="utf-8")

    if "transcribe" in steps:
        has_fw = importlib.util.find_spec("faster_whisper") is not None
        has_oai = importlib.util.find_spec("whisper") is not None
        if not has_fw and not has_oai:
            raise HTTPException(
                status_code=503,
                detail="Live transcription requires 'faster-whisper' or 'openai-whisper'. Precomputed transcripts remain available.",
            )
        wav_input = _find_preprocessed_wav(safe_stem) or src
        tr = audio_pipeline.transcribe(wav_input, model_name=model_name, vad_filter=vad_filter)
        t_json_dst.parent.mkdir(parents=True, exist_ok=True)
        t_json_dst.write_text(json.dumps(tr, indent=2, ensure_ascii=False), encoding="utf-8")
        t_txt_dst.write_text(
            "\n".join(f"[{_fmt_time(s['start'])}] {s['text']}" for s in tr["segments"]),
            encoding="utf-8",
        )

    if "summarize" in steps:
        t_path = _find_transcript_path(safe_stem)
        if not t_path:
            raise HTTPException(
                status_code=400,
                detail=f"No transcript available for '{safe_stem}'. Run transcription first.",
            )
        tr = json.loads(t_path.read_text(encoding="utf-8"))
        summ = audio_pipeline.summarize(tr)
        s_json_dst.parent.mkdir(parents=True, exist_ok=True)
        s_json_dst.write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")

    log_activity(
        "audio",
        "process",
        f"Ran {steps} on '{safe_stem}' (model={model_name}, hum={hum_freq_hz}Hz, denoise={eff_denoise}, vad={vad_filter})",
    )
    return {
        "id": safe_stem,
        "steps_completed": steps,
        "preprocess_info": preprocess_info,
        "status": "ok",
    }


def ask_recording(stem: str, question: str, top_k: int = 4) -> dict[str, Any]:
    import audio_pipeline

    t_path = _find_transcript_path(stem)
    if not t_path:
        raise HTTPException(
            status_code=404,
            detail=f"Transcript not found for '{stem}'. Run transcription first.",
        )
    tr = json.loads(t_path.read_text(encoding="utf-8"))
    if not tr.get("segments"):
        return {"answer": "Transcript has no timestamped segments.", "sources": []}
    res = audio_pipeline.answer(tr, question, top_k=top_k)
    log_activity("audio", "ask", f"Asked '{stem}': {question[:60]}")
    return res


def evaluate_recording_wer(
    stem: str,
    reference_text: str | None = None,
    start: float = 0.0,
    end: float = 90.0,
) -> dict[str, Any]:
    import evaluate_wer

    t_path = _find_transcript_path(stem)
    if not t_path:
        raise HTTPException(status_code=404, detail=f"Transcript not found for '{stem}'.")

    ref = (reference_text or "").strip()
    if not ref:
        ref_path = AUDIO_MODULE_DIR / "refs" / f"{stem}.txt"
        if not ref_path.exists():
            raise HTTPException(
                status_code=400,
                detail="No reference text provided and no ref file found in BeyondVision_Audio_Module/refs/.",
            )
        ref = ref_path.read_text(encoding="utf-8").strip()

    tr = json.loads(t_path.read_text(encoding="utf-8"))
    segs = [s for s in tr.get("segments", []) if start <= s["start"] < end]
    hyp = " ".join(s["text"] for s in segs).strip()
    if not hyp:
        raise HTTPException(
            status_code=400,
            detail=f"No transcript segments found between {start}s and {end}s.",
        )

    metrics = evaluate_wer.wer(ref, hyp)
    wer_pct = round(metrics["WER"] * 100.0, 2)
    log_activity("audio", "wer", f"WER on '{stem}' ({start}-{end}s): {wer_pct}%")
    return {
        "wer_percent": wer_pct,
        "accuracy_percent": round(max(0.0, 100.0 - wer_pct), 2),
        "ref_words": metrics["ref_words"],
        "hyp_words": metrics["hyp_words"],
        "substitutions": metrics["substitutions"],
        "deletions": metrics["deletions"],
        "insertions": metrics["insertions"],
        "reference_text": ref,
        "predicted_text": hyp,
    }


def export_transcript(stem: str, fmt: str = "txt") -> tuple[str, str, str]:
    """Return (content, media_type, download_filename)."""
    if fmt == "json":
        p = _find_transcript_path(stem)
        if not p:
            raise HTTPException(status_code=404, detail=f"Transcript JSON not found for '{stem}'.")
        return p.read_text(encoding="utf-8"), "application/json", f"{stem}_transcript.json"

    txt_p = _find_transcript_txt_path(stem)
    if txt_p:
        return txt_p.read_text(encoding="utf-8"), "text/plain", f"{stem}_transcript.txt"

    j_p = _find_transcript_path(stem)
    if not j_p:
        raise HTTPException(status_code=404, detail=f"Transcript not found for '{stem}'.")
    tr = json.loads(j_p.read_text(encoding="utf-8"))
    content = "\n".join(f"[{_fmt_time(s['start'])}] {s['text']}" for s in tr.get("segments", []))
    return content, "text/plain", f"{stem}_transcript.txt"


def search_audio_transcripts(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Search across all available audio transcripts using TF-IDF passage matching."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    passages: list[dict[str, Any]] = []
    for rec in _discover_recordings():
        t_path = _find_transcript_path(rec["id"])
        if not t_path:
            continue
        tr = json.loads(t_path.read_text(encoding="utf-8"))
        segs = tr.get("segments", [])
        for i in range(0, len(segs), 3):
            chunk = segs[i : i + 3]
            if not chunk:
                continue
            passages.append(
                {
                    "recording_id": rec["id"],
                    "time": f"{_fmt_time(chunk[0]['start'])} - {_fmt_time(chunk[-1]['end'])}",
                    "text": " ".join(c["text"] for c in chunk),
                }
            )

    if not passages:
        return []

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform([p["text"] for p in passages])
    sims = cosine_similarity(vec.transform([query]), mat).ravel()
    ranked = sims.argsort()[::-1][:top_k]
    return [
        {**passages[int(i)], "score": round(float(sims[int(i)]), 3)}
        for i in ranked
        if sims[int(i)] > 0.02
    ]

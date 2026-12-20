"""Runs the whole pipeline for one video (used by the Streamlit upload tab)."""
from pathlib import Path

from chunk_text import chunk_lecture
from config import WHISPER_MODEL
from create_embeddings import build_index
from extract_audio import extract_audio
from transcribe import transcribe_lecture
import retrieve


def process_video(
    video_path,
    progress=print,
    clean_audio: bool = True,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
    vad_filter: bool = True,
):
    progress("1/4 Extracting & standardizing audio...")
    lecture_id = extract_audio(
        Path(video_path),
        clean_audio=clean_audio,
        highpass_hz=highpass_hz,
        hum_freq_hz=hum_freq_hz,
        denoise_mode=denoise_mode,
    )
    progress("2/4 Transcribing with Whisper (CPU int8 + VAD)...")
    transcribe_lecture(lecture_id, model=None, vad_filter=vad_filter, model_name=WHISPER_MODEL)
    progress("3/4 Chunking transcript...")
    chunk_lecture(lecture_id)
    progress("4/4 Rebuilding vector index...")
    build_index()
    retrieve.reset()
    progress("Done!")
    return lecture_id

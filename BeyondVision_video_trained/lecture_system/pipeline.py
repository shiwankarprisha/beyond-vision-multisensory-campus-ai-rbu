"""Runs the whole pipeline for one video (used by the Streamlit upload tab)."""
from pathlib import Path

from chunk_text import chunk_lecture
from config import WHISPER_MODEL
from create_embeddings import build_index
from extract_audio import extract_audio
from transcribe import transcribe_lecture
import retrieve


def process_video(video_path, progress=print):
    progress("1/4 Extracting audio...")
    lecture_id = extract_audio(Path(video_path))
    progress("2/4 Transcribing with Whisper (slow on CPU)...")
    import whisper
    transcribe_lecture(lecture_id, whisper.load_model(WHISPER_MODEL))
    progress("3/4 Chunking transcript...")
    chunk_lecture(lecture_id)
    progress("4/4 Rebuilding vector index...")
    build_index()
    retrieve.reset()
    progress("Done!")
    return lecture_id

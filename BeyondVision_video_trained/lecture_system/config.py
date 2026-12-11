"""Shared paths and helpers for the MIT Lecture Understanding System."""
import os
import re
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
LS_DIR = BASE_DIR / "lecture_system"
VIDEO_DIR = BASE_DIR / "Video_Dataset" / "MIT_Lectures"
AUDIO_DIR = LS_DIR / "audio"
TRANSCRIPT_DIR = LS_DIR / "transcripts"
CHUNK_DIR = LS_DIR / "chunks"
VECTOR_DIR = LS_DIR / "vector_db"
SUMMARY_DIR = LS_DIR / "summaries"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

for _d in (VIDEO_DIR, AUDIO_DIR, TRANSCRIPT_DIR, CHUNK_DIR, VECTOR_DIR, SUMMARY_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def find_ffmpeg():
    """Return path to ffmpeg executable (system PATH or imageio-ffmpeg fallback)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def lecture_id_from_video(path):
    """MIT6_0001F16_Lecture_01_300k.mp4 -> Lecture_01 (other names are cleaned up)."""
    stem = Path(path).stem
    m = re.search(r"Lecture_(\d+)", stem)
    if m:
        return f"Lecture_{int(m.group(1)):02d}"
    return re.sub(r"\W+", "_", stem).strip("_")


def matches(lecture_id, only):
    """True if no filter is given or the filter ('1', '01', 'Lecture_01') matches."""
    if not only:
        return True
    only = str(only)
    if only.isdigit():
        only = f"{int(only):02d}"
    return only in lecture_id


def fmt_time(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

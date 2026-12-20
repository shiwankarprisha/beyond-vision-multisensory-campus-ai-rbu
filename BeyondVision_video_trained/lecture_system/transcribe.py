"""Step 4: transcribe each WAV with Whisper (timestamped segments).

Usage:  python lecture_system/transcribe.py            (all lectures that have a WAV)
        python lecture_system/transcribe.py --only 1
        python lecture_system/transcribe.py --model small   (slower, more accurate)
"""
import argparse
import importlib.util
import json
import sys
import wave
from pathlib import Path

import numpy as np

from config import AUDIO_DIR, TRANSCRIPT_DIR, WHISPER_MODEL, matches

_AUDIO_MOD_DIR = Path(__file__).resolve().parents[2] / "BeyondVision_Audio_Module"


def _load_audio(audio_path):
    """Load 16 kHz mono 16-bit WAV directly so Whisper doesn't require ffmpeg on PATH."""
    with wave.open(str(audio_path), "rb") as wf:
        if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
            pcm = wf.readframes(wf.getnframes())
            return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return str(audio_path)


def transcribe_lecture(lecture_id, model=None, force=False, vad_filter=True, model_name=WHISPER_MODEL):
    out_path = TRANSCRIPT_DIR / f"{lecture_id}.json"
    if out_path.exists() and not force:
        print(f"[skip] {out_path.name} already exists")
        return
    audio_path = AUDIO_DIR / f"{lecture_id}.wav"
    print(f"Transcribing {audio_path.name} (this can take a while on CPU)...")

    if model is None and _AUDIO_MOD_DIR.exists():
        if str(_AUDIO_MOD_DIR) not in sys.path:
            sys.path.insert(0, str(_AUDIO_MOD_DIR))
        import audio_pipeline

        res = audio_pipeline.transcribe(
            audio_path,
            model_name=model_name,
            language="en",
            vad_filter=vad_filter,
        )
        output = {
            "text": res["text"],
            "segments": res["segments"],
            "engine": res.get("engine"),
            "vad_filter": res.get("vad_filter"),
        }
    else:
        if model is None:
            import whisper
            model = whisper.load_model(model_name)
        result = model.transcribe(_load_audio(audio_path), fp16=False, language="en")
        output = {
            "text": result["text"],
            "segments": [
                {"start": s["start"], "end": s["end"], "text": s["text"]}
                for s in result["segments"]
            ],
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)
    print("Transcription completed:", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    parser.add_argument("--model", default=WHISPER_MODEL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    wavs = [p for p in sorted(AUDIO_DIR.glob("*.wav")) if matches(p.stem, args.only)]
    todo = [p for p in wavs if args.force or not (TRANSCRIPT_DIR / f"{p.stem}.json").exists()]
    if not todo:
        print("Nothing to transcribe.")
        return

    use_shared = _AUDIO_MOD_DIR.exists() and importlib.util.find_spec("faster_whisper") is not None
    model = None
    if not use_shared:
        import whisper
        model = whisper.load_model(args.model)
    for wav in todo:
        transcribe_lecture(wav.stem, model=model, force=args.force, model_name=args.model)


if __name__ == "__main__":
    main()

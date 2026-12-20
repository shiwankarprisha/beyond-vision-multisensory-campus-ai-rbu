"""Step 3: extract 16 kHz mono WAV audio from every lecture video."""
import argparse
import subprocess
import sys
from pathlib import Path

from config import AUDIO_DIR, VIDEO_DIR, find_ffmpeg, lecture_id_from_video, matches

_AUDIO_MOD_DIR = Path(__file__).resolve().parents[2] / "BeyondVision_Audio_Module"


def extract_audio(
    video_path,
    force=False,
    clean_audio: bool = True,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
):
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise SystemExit("FFmpeg not found. Install imageio-ffmpeg or add ffmpeg to PATH.")
    lecture_id = lecture_id_from_video(video_path)
    audio_path = AUDIO_DIR / f"{lecture_id}.wav"
    if audio_path.exists() and not force:
        print(f"[skip] {audio_path.name} already exists")
        return lecture_id

    if clean_audio and _AUDIO_MOD_DIR.exists():
        if str(_AUDIO_MOD_DIR) not in sys.path:
            sys.path.insert(0, str(_AUDIO_MOD_DIR))
        try:
            import audio_pipeline

            hum_val: int | str | None = (
                "auto"
                if str(hum_freq_hz).strip().lower() == "auto"
                else (None if not hum_freq_hz else int(hum_freq_hz))
            )
            info = audio_pipeline.standardize(
                Path(video_path),
                audio_path,
                highpass_hz=highpass_hz,
                hum_freq_hz=hum_val,
                denoise_mode=denoise_mode,
            )
            print(f"Audio extracted & cleaned ({info.get('filters_applied')}): {audio_path}")
            return lecture_id
        except Exception as exc:
            print(f"[warn] Audio cleaning fallback to raw FFmpeg extraction: {exc}")

    command = [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(audio_path)]
    subprocess.run(command, check=True)
    print("Audio extracted successfully! Saved at:", audio_path)
    return lecture_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="lecture number or id, e.g. 1 or Lecture_01")
    parser.add_argument("--force", action="store_true", help="redo even if the WAV exists")
    args = parser.parse_args()

    videos = sorted(VIDEO_DIR.rglob("*.mp4"))
    if not videos:
        raise SystemExit(f"No .mp4 files found in {VIDEO_DIR}")
    for video in videos:
        if matches(lecture_id_from_video(video), args.only):
            extract_audio(video, args.force)


if __name__ == "__main__":
    main()

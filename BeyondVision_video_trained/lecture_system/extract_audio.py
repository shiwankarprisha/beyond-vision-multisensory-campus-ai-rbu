"""Step 3: extract 16 kHz mono WAV audio from every lecture video.

Usage:  python lecture_system/extract_audio.py            (all lectures)
        python lecture_system/extract_audio.py --only 1   (Lecture 1 only)
"""
import argparse
import subprocess

from config import AUDIO_DIR, VIDEO_DIR, find_ffmpeg, lecture_id_from_video, matches


def extract_audio(video_path, force=False):
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise SystemExit("FFmpeg not found. Install imageio-ffmpeg or add ffmpeg to PATH.")
    lecture_id = lecture_id_from_video(video_path)
    audio_path = AUDIO_DIR / f"{lecture_id}.wav"
    if audio_path.exists() and not force:
        print(f"[skip] {audio_path.name} already exists")
        return lecture_id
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

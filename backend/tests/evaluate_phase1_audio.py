"""Phase 1 Evaluation: Controlled Before/After WER & Clean-Speech Regression Benchmark.

Evaluates:
1. Clean-speech regression check on Interview_Audio (0-90s) and Presentation_Audio (0-90s)
   against verified ground-truth refs/Interview_Audio.txt & refs/Presentation_Audio.txt.
2. Controlled noisy/buzzing audio (synthetic 50 Hz + harmonics hum, 60 Hz hum, and
   background Gaussian noise added to temporary 90s slices) comparing:
   - Baseline: Raw noisy audio -> Faster-Whisper int8 (no filters, no VAD)
   - Proposed: High-pass 85 Hz + 50/60 Hz Notch + Optional Denoise + Faster-Whisper int8 (VAD=True)
3. Video lecture audio extraction integration test using a temporary 10s MP4 clip
   with injected 50 Hz hum verifying extract_audio() notch suppression.

Never modifies original datasets, refs, or precomputed transcripts.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
AUDIO_MOD_DIR = REPO_ROOT / "BeyondVision_Audio_Module"
VIDEO_LS_DIR = REPO_ROOT / "BeyondVision_video_trained" / "lecture_system"
EVAL_TMP_DIR = BACKEND_DIR / "runtime" / "phase1_eval_tmp"

for p in (str(AUDIO_MOD_DIR), str(VIDEO_LS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audio_pipeline  # noqa: E402
import evaluate_wer  # noqa: E402
import extract_audio  # noqa: E402


def _extract_segment_wav(src: Path, dst: Path, seconds: float = 90.0) -> tuple[np.ndarray, int]:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src), "-t", str(seconds),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst),
        ],
        check=True,
    )
    y, sr = sf.read(str(dst), dtype="float32", always_2d=False)
    return np.asarray(y, dtype="float32"), int(sr)


def _inject_noise(
    y: np.ndarray,
    sr: int,
    hum_hz: int | None = 50,
    hum_amp: float = 0.08,
    noise_snr_db: float | None = 8.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(len(y), dtype=np.float32) / float(sr)
    out = y.astype(np.float32).copy()

    if hum_hz:
        # Realistic mains buzz with fundamental + 2nd & 3rd harmonics
        buzz = (
            hum_amp * np.sin(2.0 * np.pi * hum_hz * t)
            + (hum_amp * 0.65) * np.sin(2.0 * np.pi * (2 * hum_hz) * t)
            + (hum_amp * 0.35) * np.sin(2.0 * np.pi * (3 * hum_hz) * t)
        ).astype(np.float32)
        out = out + buzz

    if noise_snr_db is not None:
        sig_power = float(np.mean(np.square(y)) + 1e-12)
        noise_power = sig_power / (10.0 ** (noise_snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=len(y)).astype(np.float32)
        out = out + noise

    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out / peak * 0.95
    return out


def _transcribe_and_wer(wav_path: Path, ref_text: str, model_name: str, vad: bool) -> dict:
    t0 = time.perf_counter()
    tr = audio_pipeline.transcribe(wav_path, model_name=model_name, language="en", vad_filter=vad)
    elapsed = round(time.perf_counter() - t0, 2)
    metrics = evaluate_wer.wer(ref_text, tr["text"])
    return {
        "time_s": elapsed,
        "wer_percent": round(metrics["WER"] * 100.0, 2),
        "S": metrics["substitutions"],
        "D": metrics["deletions"],
        "I": metrics["insertions"],
        "ref_words": metrics["ref_words"],
        "hyp_words": metrics["hyp_words"],
        "engine": tr.get("engine"),
        "vad_filter": tr.get("vad_filter"),
    }


def _tone_power_at(y: np.ndarray, sr: int, freq_hz: float) -> float:
    fft = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = (freqs >= freq_hz - 2.0) & (freqs <= freq_hz + 2.0)
    return float(np.max(fft[mask])) if np.any(mask) else 0.0


def run_benchmark(model_name: str = "small") -> dict:
    EVAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"model": f"faster-whisper-{model_name}-int8", "benchmarks": [], "video_lecture_test": {}}

    cases = [
        (
            "Interview_Audio",
            AUDIO_MOD_DIR / "Audio_Dataset" / "Interview" / "Interview_Audio.wav",
            AUDIO_MOD_DIR / "refs" / "Interview_Audio.txt",
        ),
        (
            "Presentation_Audio",
            AUDIO_MOD_DIR / "Audio_Dataset" / "Project_Presentation" / "Presentation_Audio.wav",
            AUDIO_MOD_DIR / "refs" / "Presentation_Audio.txt",
        ),
    ]

    for stem, src_path, ref_path in cases:
        if not src_path.exists() or not ref_path.exists():
            continue
        ref_text = ref_path.read_text(encoding="utf-8")

        raw_90 = EVAL_TMP_DIR / f"{stem}_raw90.wav"
        y_clean, sr = _extract_segment_wav(src_path, raw_90, seconds=90.0)

        # 1. Clean-speech regression check using hum_freq_hz="auto"
        base_clean = _transcribe_and_wer(raw_90, ref_text, model_name=model_name, vad=False)

        clean_hp_auto = EVAL_TMP_DIR / f"{stem}_clean_hp_auto.wav"
        t_p0 = time.perf_counter()
        clean_info = audio_pipeline.standardize(
            raw_90, clean_hp_auto, highpass_hz=85, hum_freq_hz="auto", denoise_mode="off", trim_db=0
        )
        prep_clean_t = round(time.perf_counter() - t_p0, 2)
        prop_clean = _transcribe_and_wer(clean_hp_auto, ref_text, model_name=model_name, vad=True)
        prop_clean["preprocess_s"] = prep_clean_t
        prop_clean["hum_detected_hz"] = clean_info["hum_detected_hz"]
        prop_clean["filters_applied"] = clean_info["filters_applied"]

        # 2. 50 Hz Buzz + 8 dB Campus Noise degradation (tested with hum_freq_hz="auto")
        noisy50_wav = EVAL_TMP_DIR / f"{stem}_noisy50.wav"
        y_noisy50 = _inject_noise(y_clean, sr, hum_hz=50, hum_amp=0.14, noise_snr_db=8.0, seed=42)
        sf.write(noisy50_wav, y_noisy50, sr, subtype="PCM_16")
        base_noisy50 = _transcribe_and_wer(noisy50_wav, ref_text, model_name=model_name, vad=False)

        fixed50_wav = EVAL_TMP_DIR / f"{stem}_fixed50_auto_light.wav"
        t_p1 = time.perf_counter()
        noisy_info = audio_pipeline.standardize(
            noisy50_wav, fixed50_wav, highpass_hz=85, hum_freq_hz="auto", denoise_mode="light", trim_db=0
        )
        prep_noisy50_t = round(time.perf_counter() - t_p1, 2)
        prop_noisy50 = _transcribe_and_wer(fixed50_wav, ref_text, model_name=model_name, vad=True)
        prop_noisy50["preprocess_s"] = prep_noisy50_t
        prop_noisy50["hum_detected_hz"] = noisy_info["hum_detected_hz"]
        prop_noisy50["filters_applied"] = noisy_info["filters_applied"]

        # Measure 50 Hz buzz attenuation in dB
        y_fixed50, _ = sf.read(fixed50_wav, dtype="float32")
        p_before = _tone_power_at(y_noisy50, sr, 50.0)
        p_after = _tone_power_at(y_fixed50, sr, 50.0)
        atten_db = round(20.0 * float(np.log10((p_before + 1e-9) / (p_after + 1e-9))), 1)

        report["benchmarks"].append(
            {
                "recording": stem,
                "clean_baseline_wer": base_clean,
                "clean_auto_filtered_wer": prop_clean,
                "noisy_50hz_8db_baseline_wer": base_noisy50,
                "noisy_50hz_8db_phase1_auto_light_wer": prop_noisy50,
                "hum_50hz_attenuation_db": atten_db,
            }
        )

    # 3. 60 Hz hum verification + Video Lecture MP4 extraction integration check
    src_10 = EVAL_TMP_DIR / "vid_src10.wav"
    y10, sr = _extract_segment_wav(
        AUDIO_MOD_DIR / "Audio_Dataset" / "Interview" / "Interview_Audio.wav",
        src_10,
        seconds=10.0,
    )
    y_hum60 = _inject_noise(y10, sr, hum_hz=60, hum_amp=0.14, noise_snr_db=None, seed=7)
    hum60_wav = EVAL_TMP_DIR / "hum60_in.wav"
    sf.write(hum60_wav, y_hum60, sr, subtype="PCM_16")

    tmp_mp4 = EVAL_TMP_DIR / "phase1_test_lecture.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x120:d=10",
            "-i", str(hum60_wav), "-shortest", "-c:v", "libx264", "-c:a", "aac", str(tmp_mp4),
        ],
        check=True,
    )

    import config as vid_cfg
    orig_audio_dir = extract_audio.AUDIO_DIR
    try:
        extract_audio.AUDIO_DIR = EVAL_TMP_DIR
        lec_id = extract_audio.extract_audio(
            tmp_mp4,
            force=True,
            clean_audio=True,
            highpass_hz=85,
            hum_freq_hz="auto",
            denoise_mode="off",
        )
        out_wav = EVAL_TMP_DIR / f"{lec_id}.wav"
        y_out, _ = sf.read(out_wav, dtype="float32")
        detected_vid_hum = audio_pipeline.detect_mains_hum(y_hum60, sr)
        p60_in = _tone_power_at(y_hum60, sr, 60.0)
        p60_out = _tone_power_at(y_out, sr, 60.0)
        atten60_db = round(20.0 * float(np.log10((p60_in + 1e-9) / (p60_out + 1e-9))), 1)
        report["video_lecture_test"] = {
            "lecture_id": lec_id,
            "hum_detected_hz_in_auto": detected_vid_hum,
            "hum_60hz_attenuation_db": atten60_db,
            "output_wav_exists": out_wav.exists(),
        }
    finally:
        extract_audio.AUDIO_DIR = orig_audio_dir
        _ = vid_cfg  # keep reference clean

    out_json = EVAL_TMP_DIR / "phase1_wer_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark("small")

"""Phase 5 Milestone 5.2 Evaluation:
- Two-stage grounded synthesis (Stage A deterministic analysis + Stage B FLAN-T5 <= 512 tokens)
- Audio+Text, Video+Text, Sensor+Text, Video+Sensor (potential conflict), 3+ modalities, unanswerable, missing modality
- Citation traceability, Observed vs Model Prediction vs Document Guidance labels, token-budget compliance, CPU latency & RSS memory
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.core.state import clear_cross_modal_history, get_cross_modal_history, get_shared_minilm  # noqa: E402
from app.services import audio_service, cross_modal_service, sensor_service, text_service, video_service  # noqa: E402


def get_rss_mb() -> float:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2)
    except Exception:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        p = PMC()
        p.cb = ctypes.sizeof(PMC)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb):
            return round(p.WorkingSetSize / (1024 ** 2), 2)
    return 0.0


def run_evaluation() -> None:
    rss_start = get_rss_mb()
    print(f"=== MILESTONE 5.2 CROSS-MODAL SYNTHESIS EVALUATION (CPU cores={os.cpu_count()}, start RSS={rss_start} MB) ===")

    # Warm Text + Shared MiniLM once and confirm single shared instance
    text_service._get_components()
    m_shared = get_shared_minilm(local_files_only=True)
    audio_service.search_audio_transcripts("warmup", top_k=1)
    video_service.retrieve_lecture_chunks("warmup", k=1)
    assert video_service._LECTURE_INDEX_CACHE.get("model") is m_shared, "Video should share MiniLM singleton"
    rss_warm = get_rss_mb()
    print(f"- Warmed BGE-small + FLAN-T5-small + single shared MiniLM; RSS={rss_warm} MB (+{round(rss_warm - rss_start, 2)} MB)")

    orig_hist = get_cross_modal_history()
    sample_yolo_empty = [
        {
            "analysis_id": "yolo_eval_empty0",
            "source": "EmptyLab_clip.mp4",
            "created_at": "2026-12-20T14:00:00Z",
            "summary": "Detected 0 object(s) across 3 sampled frames in EmptyLab_clip.mp4.",
            "class_counts": {},
            "total_detections": 0,
            "enhancement_summary": {"frames_total": 3, "frames_enhanced": 0, "severe_blur_frames": 0},
            "frames": [
                {"frame_index": 0, "timestamp": "00:00.0", "detections": []},
                {"frame_index": 1, "timestamp": "00:02.0", "detections": []},
            ],
        }
    ]

    try:
        scenarios: list[tuple[str, str, list[str], dict[str, Any]]] = [
            (
                "1_Audio+Text",
                "Compare cyberbullying reporting precautions from the student presentation audio with campus safety guidance.",
                ["audio", "text"],
                {},
            ),
            (
                "2_Video+Text",
                "Compare while loops and branching in MIT 6.0001 Lecture 2 video with the Lecture 2 slides.",
                ["video", "text"],
                {},
            ),
            (
                "3_Sensor+Text",
                "Compare room air quality CO2 peaks from the sensor logs with OSHA 3404 laboratory safety guidance.",
                ["sensor", "text"],
                {},
            ),
            (
                "4_Video+Sensor_Conflict",
                "Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?",
                ["video", "sensor"],
                {"yolo_fixture": sample_yolo_empty},
            ),
            (
                "5_MultiModality_All4",
                "Connect MIT 6.0001 variables lecture video, lecture slides, MS Excel interview skills audio, and indoor CO2 air quality readings.",
                ["audio", "video", "text", "sensor"],
                {},
            ),
            (
                "6_Unanswerable_Negative",
                "How do you bake a chocolate souffle on Mars permafrost?",
                ["audio", "video", "text", "sensor"],
                {},
            ),
            (
                "7_Missing_Modality",
                "Compare OSHA PPE controls with recorded audio discussions.",
                ["audio", "text"],
                {"fail_audio": True},
            ),
        ]

        all_citation_ok = True
        all_budget_ok = True
        latencies: list[float] = []

        for name, q, mods, opts in scenarios:
            t0 = time.perf_counter()
            if opts.get("yolo_fixture"):
                with patch.object(video_service, "get_video_analyses", return_value=opts["yolo_fixture"]):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            elif opts.get("fail_audio"):
                with patch.object(audio_service, "search_audio_transcripts", side_effect=RuntimeError("audio offline")):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            else:
                res = cross_modal_service.ask_cross_modal(q, mods)
            dt = round(time.perf_counter() - t0, 3)
            latencies.append(dt)

            tb = res["retrieval_diagnostics"].get("token_budget", {})
            budget_ok = bool(tb.get("within_budget", False)) and int(tb.get("prompt_tokens", 0)) <= 512
            all_budget_ok = all_budget_ok and budget_ok

            ev_locators = {(it["source_label"], it["source_locator"]) for it in res["evidence_items"]}
            cite_ok = all((s["source_label"], s["source_locator"]) in ev_locators for s in res["supporting_sources"])
            all_citation_ok = all_citation_ok and cite_ok

            rel_types = [c["type"] for c in res["conflicts_or_gaps"]]
            matched_mods = [m for m, d in res["modality_availability"].items() if d.get("status") == "matched"]
            print(f"\n[{name}] latency={dt:.3f}s | matched={matched_mods} | items={len(res['evidence_items'])} | "
                  f"prompt_tokens={tb.get('prompt_tokens')}/512 | per_mod_tok={tb.get('per_modality_tokens')} | "
                  f"cite_exact={cite_ok} | rel_types={rel_types}")
            print(f"  Synthesis: {res['synthesis']}")
            for cg in res["conflicts_or_gaps"]:
                if cg["type"] in ("potential_conflict", "insufficient_comparison", "supporting"):
                    print(f"  - [{cg['type']}] {cg['summary']}")

        rss_end = get_rss_mb()
        print(
            f"\nSUMMARY: cases={len(scenarios)}, avg_latency={round(sum(latencies)/len(latencies), 3)}s, "
            f"all_within_512_tokens={all_budget_ok}, all_citations_traceable={all_citation_ok}, end_RSS={rss_end} MB"
        )
    finally:
        # Restore cross_modal_history so evaluation leaves zero state artifacts
        from app.core.state import _LOCK, CROSS_MODAL_HISTORY_FILE, _write_json
        with _LOCK:
            _write_json(CROSS_MODAL_HISTORY_FILE, orig_hist)


if __name__ == "__main__":
    run_evaluation()

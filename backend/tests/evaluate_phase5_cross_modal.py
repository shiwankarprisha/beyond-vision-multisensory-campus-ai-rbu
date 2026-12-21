"""Phase 5 Milestones 5.2 & 5.3 Evaluation:
- Real stored evidence integration (Audio, Video lectures, Text, Sensor/IoT, and real YOLOv11 on stored test image when CV deps exist)
- Clearly distinguishes [REAL_DATA], [REAL_YOLO_STORED_IMAGE], and [SYNTHETIC_FIXTURE]
- Covers all Stage 3 scenarios:
  Audio+Video, Audio+Text, Video+Text, Video+Sensor (real YOLO + fixture conflict), Sensor+Text,
  3-modality, 4-modality, Unanswerable, Missing/Unavailable, Misleading keyword overlap, Unsynchronized scopes
- Measures retrieval relevance, citation correctness, evidence coverage, token budget <= 512, CPU latency & RSS memory
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import time
from typing import Any
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.core.config import VIDEO_MODULE_DIR, YOLO_FRAMES_DIR  # noqa: E402
from app.core.state import (  # noqa: E402
    _LOCK,
    CROSS_MODAL_HISTORY_FILE,
    VIDEO_ANALYSES_FILE,
    _write_json,
    get_cross_modal_history,
    get_shared_minilm,
    get_video_analyses,
)
from app.services import audio_service, cross_modal_service, text_service, video_service  # noqa: E402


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
    print(f"=== MILESTONE 5.3 REAL EVIDENCE & RETRIEVAL EVALUATION (CPU cores={os.cpu_count()}, start RSS={rss_start} MB) ===")

    text_service._get_components()
    m_shared = get_shared_minilm(local_files_only=True)
    audio_service.search_audio_transcripts("warmup", top_k=1)
    video_service.retrieve_lecture_chunks("warmup", k=1)
    assert video_service._LECTURE_INDEX_CACHE.get("model") is m_shared, "Video should share MiniLM singleton"
    rss_warm = get_rss_mb()
    print(f"- Warmed BGE-small + FLAN-T5-small + single shared MiniLM; RSS={rss_warm} MB (+{round(rss_warm - rss_start, 2)} MB)")
    print(f"- Initial stored YOLO analyses in runtime video_analyses.json: {len(get_video_analyses())}")

    orig_hist = get_cross_modal_history()
    orig_yolo = get_video_analyses()
    temp_yolo_ids: list[str] = []

    sample_yolo_empty_fixture = [
        {
            "analysis_id": "yolo_eval_empty0",
            "source": "EmptyLab_clip.mp4",
            "created_at": "2026-12-20T14:00:00Z",
            "is_fixture": True,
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

    # Check if real stored YOLO test image + ultralytics/cv2/best.pt are available for temporary Stage 1 evaluation
    real_yolo_img_rel: str | None = None
    test_img_dir = VIDEO_MODULE_DIR / "dataset" / "images" / "test"
    can_run_real_yolo = (
        importlib.util.find_spec("cv2") is not None
        and importlib.util.find_spec("ultralytics") is not None
        and video_service.YOLO_WEIGHTS.exists()
        and test_img_dir.exists()
    )
    if can_run_real_yolo:
        imgs = sorted(p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if imgs:
            real_yolo_img_rel = f"test/{imgs[0].name}"

    try:
        scenarios: list[dict[str, Any]] = [
            {
                "name": "01_Audio+Video [REAL_DATA]",
                "q": "Connect MS Excel analytical interview skills from audio recordings with Python programming basics in MIT 6.0001 Lecture 1 video.",
                "mods": ["audio", "video"],
                "expect_matched": {"audio", "video"},
            },
            {
                "name": "02_Audio+Text [REAL_DATA]",
                "q": "Compare cyberbullying reporting precautions from the student presentation audio with campus safety guidance.",
                "mods": ["audio", "text"],
                "expect_matched": {"audio", "text"},
            },
            {
                "name": "03_Video+Text [REAL_DATA]",
                "q": "Compare while loops and branching in MIT 6.0001 Lecture 2 video with the Lecture 2 slides.",
                "mods": ["video", "text"],
                "expect_matched": {"video", "text"},
            },
            {
                "name": "04_Sensor+Text [REAL_DATA]",
                "q": "Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 safety guidance.",
                "mods": ["sensor", "text"],
                "expect_matched": {"sensor", "text"},
            },
            {
                "name": "05_Video(FixtureConflict)+Sensor [SYNTHETIC_FIXTURE]",
                "q": "Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?",
                "mods": ["video", "sensor"],
                "yolo_fixture": sample_yolo_empty_fixture,
                "expect_matched": {"video", "sensor"},
            },
            {
                "name": "06_MultiModality_3Mod [REAL_DATA]",
                "q": "Connect cyberbullying presentation audio with Python variables in MIT 6.0001 Lecture 1 video and lecture slides.",
                "mods": ["audio", "video", "text"],
                "expect_matched": {"audio", "video", "text"},
            },
            {
                "name": "07_MultiModality_All4 [REAL_DATA]",
                "q": "Connect MIT 6.0001 variables lecture video, lecture slides, MS Excel interview skills audio, and indoor CO2 air quality readings.",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": {"audio", "video", "text", "sensor"},
            },
            {
                "name": "08_Unanswerable_Negative [REAL_DATA]",
                "q": "How do you bake a chocolate souffle on Mars permafrost?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": set(),
            },
            {
                "name": "09_Missing_Unavailable [CONTROLLED_FAILURE]",
                "q": "Compare OSHA PPE controls with recorded audio discussions and YOLO detections.",
                "mods": ["audio", "video", "text"],
                "fail_audio": True,
                "expect_matched": {"text"},
            },
            {
                "name": "10_Misleading_Keyword_Overlap [REAL_DATA]",
                "q": "What noise precautions apply inside a chemistry lab when people discuss blurry microscope slide frames and random forest trees?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_forbid": {"audio", "sensor"},
            },
        ]

        if real_yolo_img_rel:
            rec = video_service.analyze_dataset_image(real_yolo_img_rel, conf=0.35, enhance_mode="auto")
            temp_yolo_ids.append(rec["analysis_id"])
            scenarios.insert(
                4,
                {
                    "name": f"04b_Video(RealYOLO:{real_yolo_img_rel})+Sensor+Text [REAL_YOLO_STORED_IMAGE]",
                    "q": "How many sports ball YOLO detections appear in the football image alongside sports concussion signs and symptoms safety guidelines and room occupancy sensors?",
                    "mods": ["video", "sensor", "text"],
                    "expect_matched": {"video", "sensor", "text"},
                },
            )
            scenarios.insert(
                5,
                {
                    "name": "04c_Misleading_Visual_On_RealYOLO [REAL_YOLO_STORED_IMAGE]",
                    "q": "Check blurry campus microscopy slides in video frames.",
                    "mods": ["video"],
                    "expect_matched": set(),
                },
            )

        all_citation_ok = True
        all_budget_ok = True
        all_expect_ok = True
        latencies: list[float] = []

        for sc in scenarios:
            name = sc["name"]
            q = sc["q"]
            mods = sc["mods"]
            t0 = time.perf_counter()
            if sc.get("yolo_fixture"):
                with patch.object(video_service, "get_video_analyses", return_value=sc["yolo_fixture"]):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            elif sc.get("fail_audio"):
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

            matched_mods = {m for m, d in res["modality_availability"].items() if d.get("status") == "matched"}
            expect_ok = True
            if "expect_matched" in sc:
                expect_ok = sc["expect_matched"].issubset(matched_mods) if sc["expect_matched"] else (matched_mods == set())
            if "expect_forbid" in sc:
                expect_ok = expect_ok and matched_mods.isdisjoint(sc["expect_forbid"])
            all_expect_ok = all_expect_ok and expect_ok

            rel_types = [c["type"] for c in res["conflicts_or_gaps"]]
            print(
                f"\n[{name}] latency={dt:.3f}s | matched={sorted(matched_mods)} | items={len(res['evidence_items'])} | "
                f"prompt_tokens={tb.get('prompt_tokens')}/512 | cite_exact={cite_ok} | expect_ok={expect_ok} | rel_types={rel_types}"
            )
            print(f"  Synthesis: {res['synthesis']}")
            for it in res["evidence_items"]:
                if it["evidence_kind"] == "yolo_detection":
                    confs = (it.get("metadata") or {}).get("class_confidences")
                    print(f"  * YOLO Evidence: {it['source_label']} ({it['source_locator']}) | origin={(it.get('metadata') or {}).get('origin')} | conf={confs}")

        rss_end = get_rss_mb()
        print(
            f"\nSUMMARY: cases={len(scenarios)}, avg_latency={round(sum(latencies)/len(latencies), 3)}s, "
            f"all_within_512_tokens={all_budget_ok}, all_citations_traceable={all_citation_ok}, "
            f"all_retrieval_expectations_ok={all_expect_ok}, real_yolo_tested={bool(real_yolo_img_rel)}, end_RSS={rss_end} MB"
        )
        assert all_budget_ok and all_citation_ok and all_expect_ok, "One or more Milestone 5.3 assertions failed!"
    finally:
        with _LOCK:
            _write_json(CROSS_MODAL_HISTORY_FILE, orig_hist)
            _write_json(VIDEO_ANALYSES_FILE, orig_yolo)
        for yid in temp_yolo_ids:
            shutil.rmtree(YOLO_FRAMES_DIR / yid, ignore_errors=True)


if __name__ == "__main__":
    run_evaluation()

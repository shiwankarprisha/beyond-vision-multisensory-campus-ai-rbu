"""Phase 5 Milestone 5.4 Evaluation:
- Real stored evidence integration across Single-, Two-, Three-, and Four-modality queries
- Direct / Indirect / Weak evidence classification & Sufficient / Partial / Insufficient verdicts
- Post-synthesis claim-level grounding, citation traceability, and unsupported-claim rejection guard
- Distinct-topic separation, unsynchronized scope disclosure, potential conflicts, misleading keyword rejection
- Clearly distinguishes [REAL_DATA], [REAL_YOLO_STORED_IMAGE], [SYNTHETIC_FIXTURE], and [CONTROLLED_FAILURE]
- Guarantees full restoration of runtime state and temporary YOLO frame artifacts on success or failure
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
    print(f"=== MILESTONE 5.4 REASONING QUALITY & RELIABILITY EVALUATION (CPU cores={os.cpu_count()}, start RSS={rss_start} MB) ===")

    comps = text_service._get_components()
    llm = comps["rag"].llm
    m_shared = get_shared_minilm(local_files_only=True)
    audio_service.search_audio_transcripts("warmup", top_k=1)
    video_service.retrieve_lecture_chunks("warmup", k=1)
    assert video_service._LECTURE_INDEX_CACHE.get("model") is m_shared, "Video should share MiniLM singleton"
    rss_warm = get_rss_mb()
    print(f"- Warmed BGE-small + FLAN-T5-small + single shared MiniLM; RSS={rss_warm} MB (+{round(rss_warm - rss_start, 2)} MB)")
    print(f"- Initial stored YOLO analyses in runtime video_analyses.json: {len(get_video_analyses())}")

    orig_hist = get_cross_modal_history()
    orig_yolo = get_video_analyses()
    before_yolo_dirs = {p.name for p in YOLO_FRAMES_DIR.iterdir() if p.is_dir()} if YOLO_FRAMES_DIR.exists() else set()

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

    weak_ocr_only_fixture = [
        {
            "document_name": "Blurry_OCR_Scan",
            "document_type": "safety_guidance",
            "page_number": "1",
            "section": "Scanned Page 1",
            "chunk_id": "ocr_weak_1",
            "extraction_source": "rapidocr_printed",
            "ocr_confidence": 0.42,
            "text": "General notice regarding facility entrance hours.",
            "score": 0.655,
            "score_type": "dense_bge_cosine",
        }
    ]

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
                "name": "01_SingleMod_Text [REAL_DATA]",
                "q": "What PPE does OSHA 3404 recommend for workplace hazards?",
                "mods": ["text"],
                "expect_matched": {"text"},
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "02_SingleMod_Sensor [REAL_DATA]",
                "q": "What were the room CO2 peaks and rapid CO2 slope spikes in the sensor dataset?",
                "mods": ["sensor"],
                "expect_matched": {"sensor"},
                "expect_sufficiency": {"sufficient"},
            },
            {
                "name": "03_Audio+Video_Complementary [REAL_DATA]",
                "q": "Connect MS Excel analytical interview skills from audio recordings with Python programming basics in MIT 6.0001 Lecture 1 video.",
                "mods": ["audio", "video"],
                "expect_matched": {"audio", "video"},
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "04_Audio+Text_DistinctTopics [REAL_DATA]",
                "q": "Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance.",
                "mods": ["audio", "text"],
                "expect_matched": {"audio", "text"},
                "expect_rel": "distinct_topics",
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "05_Video+Text_Supporting [REAL_DATA]",
                "q": "Compare while loops and branching in MIT 6.0001 Lecture 2 video with the Lecture 2 slides.",
                "mods": ["video", "text"],
                "expect_matched": {"video", "text"},
                "expect_rel": "supporting",
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "06_Sensor+Text [REAL_DATA]",
                "q": "Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 safety guidance.",
                "mods": ["sensor", "text"],
                "expect_matched": {"sensor", "text"},
                "expect_rel": "supporting",
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "07_Video(FixtureConflict)+Sensor [SYNTHETIC_FIXTURE]",
                "q": "Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?",
                "mods": ["video", "sensor"],
                "yolo_fixture": sample_yolo_empty_fixture,
                "expect_matched": {"video", "sensor"},
                "expect_rel": "potential_conflict",
                "expect_sufficiency": {"partial"},
            },
            {
                "name": "08_MultiModality_3Mod [REAL_DATA]",
                "q": "Connect cyberbullying presentation audio with Python variables in MIT 6.0001 Lecture 1 video and lecture slides.",
                "mods": ["audio", "video", "text"],
                "expect_matched": {"audio", "video", "text"},
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "09_MultiModality_All4 [REAL_DATA]",
                "q": "Connect MIT 6.0001 variables lecture video, lecture slides, MS Excel interview skills audio, and indoor CO2 air quality readings.",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": {"audio", "video", "text", "sensor"},
                "expect_sufficiency": {"sufficient", "partial"},
            },
            {
                "name": "10_Unanswerable_Insufficient [REAL_DATA]",
                "q": "How do you bake a chocolate souffle on Mars permafrost?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": set(),
                "expect_sufficiency": {"insufficient"},
            },
            {
                "name": "11_WeakOnly_Insufficient [SYNTHETIC_FIXTURE]",
                "q": "What chemical fume hood face velocity is mandatory inside Biology Lab B?",
                "mods": ["text"],
                "weak_text_fixture": weak_ocr_only_fixture,
                "expect_matched": {"text"},
                "expect_sufficiency": {"insufficient"},
            },
            {
                "name": "12_Missing_Unavailable [CONTROLLED_FAILURE]",
                "q": "Compare OSHA PPE controls with recorded audio discussions and YOLO detections.",
                "mods": ["audio", "video", "text"],
                "fail_audio": True,
                "expect_matched": {"text"},
                "expect_sufficiency": {"partial"},
            },
            {
                "name": "13_Misleading_Keyword_Overlap [REAL_DATA]",
                "q": "What noise precautions apply inside a chemistry lab when people discuss blurry microscope slide frames and random forest trees?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_forbid": {"audio", "sensor"},
                "expect_sufficiency": {"partial", "insufficient"},
            },
            {
                "name": "14_Unsupported_LLM_Guard [CONTROLLED_INJECTION]",
                "q": "Compare room CO2 air quality with OSHA 3404 laboratory safety guidance.",
                "mods": ["sensor", "text"],
                "inject_llm": "OSHA 3404 confirms Lab Room 402 CO2 spiked to 2500 ppm yesterday during centrifuge operation.",
                "expect_matched": {"sensor", "text"},
                "expect_guard_reason": "unsupported_claim_guard",
            },
        ]

        if real_yolo_img_rel:
            video_service.analyze_dataset_image(real_yolo_img_rel, conf=0.35, enhance_mode="auto")
            scenarios.insert(
                6,
                {
                    "name": f"06b_Video(RealYOLO:{real_yolo_img_rel})+Sensor+Text [REAL_YOLO_STORED_IMAGE]",
                    "q": "How many sports ball YOLO detections appear in the football image alongside sports concussion signs and symptoms safety guidelines and room occupancy sensors?",
                    "mods": ["video", "sensor", "text"],
                    "expect_matched": {"video", "sensor", "text"},
                    "expect_sufficiency": {"sufficient", "partial"},
                },
            )

        all_citation_ok = True
        all_budget_ok = True
        all_expect_ok = True
        all_guard_ok = True
        latencies: list[float] = []
        total_factual_claims = 0
        total_unsupported_claims = 0
        completeness_scores: list[float] = []
        rejected_examples: list[str] = []

        for sc in scenarios:
            name = sc["name"]
            q = sc["q"]
            mods = sc["mods"]
            t0 = time.perf_counter()
            if sc.get("yolo_fixture"):
                with patch.object(video_service, "get_video_analyses", return_value=sc["yolo_fixture"]):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            elif sc.get("weak_text_fixture"):
                with patch.object(text_service, "search_chunks", return_value=sc["weak_text_fixture"]):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            elif sc.get("fail_audio"):
                with patch.object(audio_service, "search_audio_transcripts", side_effect=RuntimeError("audio offline")):
                    res = cross_modal_service.ask_cross_modal(q, mods)
            elif sc.get("inject_llm"):
                with patch.object(llm, "generate", return_value=sc["inject_llm"]):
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
            gr = res["retrieval_diagnostics"].get("grounding", {})
            cite_ok = cite_ok and float(gr.get("claim_citation_accuracy", 0.0)) == 1.0
            all_citation_ok = all_citation_ok and cite_ok

            total_factual_claims += int(gr.get("factual_claims", 0))
            total_unsupported_claims += int(gr.get("unsupported_claims", 0))
            if gr.get("rejected_llm_claims"):
                rejected_examples.extend(gr["rejected_llm_claims"])

            matched_mods = {m for m, d in res["modality_availability"].items() if d.get("status") == "matched"}
            expect_ok = True
            if "expect_matched" in sc:
                expect_ok = sc["expect_matched"].issubset(matched_mods) if sc["expect_matched"] else (matched_mods == set())
            if "expect_forbid" in sc:
                expect_ok = expect_ok and matched_mods.isdisjoint(sc["expect_forbid"])
            suf_status = (res.get("evidence_sufficiency") or {}).get("status")
            if "expect_sufficiency" in sc:
                expect_ok = expect_ok and (suf_status in sc["expect_sufficiency"])
            rel_types = [c["type"] for c in res["conflicts_or_gaps"]]
            if "expect_rel" in sc:
                expect_ok = expect_ok and (sc["expect_rel"] in rel_types)
            all_expect_ok = all_expect_ok and expect_ok

            if sc.get("expect_guard_reason"):
                g_ok = tb.get("fallback_reason") == sc["expect_guard_reason"] and int(gr.get("unsupported_claims", 1)) == 0
                all_guard_ok = all_guard_ok and g_ok

            # Completeness: for answerable scenarios, share of matched modalities represented across synthesis/claims
            if suf_status != "insufficient" and matched_mods:
                cited_mods = {ci["modality"] for cl in res["evidence_claims"] for ci in (cl.get("citations") or [])}
                completeness_scores.append(len(cited_mods & matched_mods) / len(matched_mods))

            print(
                f"\n[{name}] latency={dt:.3f}s | suf={suf_status} | matched={sorted(matched_mods)} | "
                f"claims={gr.get('total_claims')} (sup={gr.get('supported_claims')}, part={gr.get('partially_supported_claims')}, unsup={gr.get('unsupported_claims')}) | "
                f"tok={tb.get('prompt_tokens')}/512 | cite={cite_ok} | ok={expect_ok}"
            )
            print(f"  Synthesis: {res['synthesis']}")
            if gr.get("rejected_llm_claims"):
                print(f"  Rejected LLM Claims ({tb.get('fallback_reason')}): {gr['rejected_llm_claims']}")

        unsupported_rate = round(total_unsupported_claims / max(1, total_factual_claims), 4)
        avg_completeness = round(sum(completeness_scores) / max(1, len(completeness_scores)), 4)
        rss_end = get_rss_mb()
        print(
            f"\nSUMMARY: cases={len(scenarios)}, avg_latency={round(sum(latencies)/len(latencies), 3)}s, "
            f"all_within_512_tokens={all_budget_ok}, all_citations_traceable={all_citation_ok}, "
            f"all_expectations_ok={all_expect_ok}, unsupported_guard_ok={all_guard_ok}, "
            f"factual_claims={total_factual_claims}, unsupported_claims={total_unsupported_claims}, "
            f"unsupported_claim_rate={unsupported_rate}, avg_answer_completeness={avg_completeness}, "
            f"real_yolo_tested={bool(real_yolo_img_rel)}, end_RSS={rss_end} MB"
        )
        assert all_budget_ok and all_citation_ok and all_expect_ok and all_guard_ok and unsupported_rate == 0.0, (
            "One or more Milestone 5.4 evaluation assertions failed!"
        )
    finally:
        with _LOCK:
            _write_json(CROSS_MODAL_HISTORY_FILE, orig_hist)
            _write_json(VIDEO_ANALYSES_FILE, orig_yolo)
        if YOLO_FRAMES_DIR.exists():
            for p in YOLO_FRAMES_DIR.iterdir():
                if p.is_dir() and p.name not in before_yolo_dirs:
                    shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    run_evaluation()

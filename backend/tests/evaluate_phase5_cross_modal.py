"""Phase 5 Milestone 5.5 Evaluation (comparing against Milestone 5.4 baseline):
- Real stored evidence integration across Single-, Two-, Three-, and Four-modality queries
- Comparative two-document Text queries (OSHA vs CDC), Dual-Video (Lecture + real stored YOLO), and bibliography demotion
- Direct / Indirect / Weak evidence classification & Sufficient / Partial / Insufficient verdicts
- Post-synthesis claim-level grounding, full-text verification, negation-flip & entity-swap adversarial guards
- Reports FLAN-T5 fallback rate, gold-concept recall, per-stage latency, and warm RSS memory
- Clearly separates [REAL_DATA], [REAL_YOLO_STORED_IMAGE], [SYNTHETIC_FIXTURE], [CONTROLLED_FAILURE], and [CONTROLLED_INJECTION]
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
    print(f"=== MILESTONE 5.5 REASONING QUALITY & RELIABILITY EVALUATION (CPU cores={os.cpu_count()}, start RSS={rss_start} MB) ===")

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
                "category": "real_data",
                "q": "What PPE does OSHA 3404 recommend for workplace hazards?",
                "mods": ["text"],
                "expect_matched": {"text"},
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("ppe", "osha", "protective"),
            },
            {
                "name": "02_SingleMod_Sensor [REAL_DATA]",
                "category": "real_data",
                "q": "What were the room CO2 peaks and rapid CO2 slope spikes in the sensor dataset?",
                "mods": ["sensor"],
                "expect_matched": {"sensor"},
                "expect_sufficiency": {"sufficient"},
                "gold_concepts": ("co2", "1270", "slope"),
            },
            {
                "name": "03_Audio+Video_Complementary [REAL_DATA]",
                "category": "real_data",
                "q": "Connect MS Excel analytical interview skills from audio recordings with Python programming basics in MIT 6.0001 Lecture 1 video.",
                "mods": ["audio", "video"],
                "expect_matched": {"audio", "video"},
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("excel", "python", "lecture"),
            },
            {
                "name": "04_Audio+Text_DistinctTopics [REAL_DATA]",
                "category": "real_data",
                "q": "Compare cyberbullying reporting precautions from the student presentation audio with OSHA laboratory biosafety guidance.",
                "mods": ["audio", "text"],
                "expect_matched": {"audio", "text"},
                "expect_rel": "distinct_topics",
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("cyber", "osha", "distinct"),
            },
            {
                "name": "05_Video+Text_Supporting [REAL_DATA]",
                "category": "real_data",
                "q": "Compare while loops and branching in MIT 6.0001 Lecture 2 video with the Lecture 2 slides.",
                "mods": ["video", "text"],
                "expect_matched": {"video", "text"},
                "expect_rel": "supporting",
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("lecture", "while", "branching"),
            },
            {
                "name": "06_Sensor+Text [REAL_DATA]",
                "category": "real_data",
                "q": "Compare room air quality CO2 peaks and ambient sound levels from sensor logs with OSHA 3404 safety guidance.",
                "mods": ["sensor", "text"],
                "expect_matched": {"sensor", "text"},
                "expect_rel": "supporting",
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("co2", "osha", "sound"),
            },
            {
                "name": "07_Video(FixtureConflict)+Sensor [SYNTHETIC_FIXTURE]",
                "category": "synthetic",
                "q": "Does the analyzed EmptyLab video show any person detections compared to sensor room occupancy logs?",
                "mods": ["video", "sensor"],
                "yolo_fixture": sample_yolo_empty_fixture,
                "expect_matched": {"video", "sensor"},
                "expect_rel": "potential_conflict",
                "expect_sufficiency": {"partial"},
                "gold_concepts": ("person", "occupancy", "unsynchronized"),
            },
            {
                "name": "08_MultiModality_3Mod [REAL_DATA]",
                "category": "real_data",
                "q": "Connect cyberbullying presentation audio with Python variables in MIT 6.0001 Lecture 1 video and lecture slides.",
                "mods": ["audio", "video", "text"],
                "expect_matched": {"audio", "video", "text"},
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("audio", "lecture", "python"),
            },
            {
                "name": "09_MultiModality_All4 [REAL_DATA]",
                "category": "real_data",
                "q": "Connect MIT 6.0001 variables lecture video, lecture slides, MS Excel interview skills audio, and indoor CO2 air quality readings.",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": {"audio", "video", "text", "sensor"},
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("excel", "lecture", "co2"),
            },
            {
                "name": "10_Unanswerable_Insufficient [REAL_DATA]",
                "category": "real_data",
                "q": "How do you bake a chocolate souffle on Mars permafrost?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_matched": set(),
                "expect_sufficiency": {"insufficient"},
            },
            {
                "name": "11_WeakOnly_Insufficient [SYNTHETIC_FIXTURE]",
                "category": "synthetic",
                "q": "What chemical fume hood face velocity is mandatory inside Biology Lab B?",
                "mods": ["text"],
                "weak_text_fixture": weak_ocr_only_fixture,
                "expect_matched": {"text"},
                "expect_sufficiency": {"insufficient"},
            },
            {
                "name": "12_Missing_Unavailable [CONTROLLED_FAILURE]",
                "category": "controlled_adversarial",
                "q": "Compare OSHA PPE controls with recorded audio discussions and YOLO detections.",
                "mods": ["audio", "video", "text"],
                "fail_audio": True,
                "expect_matched": {"text"},
                "expect_sufficiency": {"partial"},
            },
            {
                "name": "13_Misleading_Keyword_Overlap [REAL_DATA]",
                "category": "real_data",
                "q": "What noise precautions apply inside a chemistry lab when people discuss blurry microscope slide frames and random forest trees?",
                "mods": ["audio", "video", "text", "sensor"],
                "expect_forbid": {"audio", "sensor"},
                "expect_sufficiency": {"partial", "insufficient"},
            },
            {
                "name": "14_Unsupported_LLM_Guard [CONTROLLED_INJECTION]",
                "category": "controlled_adversarial",
                "q": "Compare room CO2 air quality with OSHA 3404 laboratory safety guidance.",
                "mods": ["sensor", "text"],
                "inject_llm": "OSHA 3404 confirms Lab Room 402 CO2 spiked to 2500 ppm yesterday during centrifuge operation.",
                "expect_matched": {"sensor", "text"},
                "expect_guard_reason": "unsupported_claim_guard",
            },
            {
                "name": "15_Comparative_OSHA_vs_CDC [REAL_DATA]",
                "category": "real_data",
                "q": "Compare laboratory safety precautions in OSHA 3404 with sports concussion precautions in CDC HEADS UP.",
                "mods": ["text"],
                "expect_matched": {"text"},
                "expect_distinct_text_docs": 2,
                "expect_synthesis_tokens": ("osha", "concussion"),
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("osha", "concussion", "safety"),
            },
            {
                "name": "16_Bibliography_Demotion [REAL_DATA]",
                "category": "real_data",
                "q": "What precautions prevent concussion injuries in youth sports athletes?",
                "mods": ["text"],
                "expect_matched": {"text"},
                "expect_non_bib_top": True,
                "expect_sufficiency": {"sufficient", "partial"},
                "gold_concepts": ("concussion", "sports", "athletes"),
            },
            {
                "name": "17_Adversarial_Negation_Flip [CONTROLLED_INJECTION]",
                "category": "controlled_adversarial",
                "q": "What PPE does OSHA 3404 recommend for workplace hazards?",
                "mods": ["text"],
                "inject_llm": "OSHA 3404 confirms protective eye goggles and personal protective equipment are not required in laboratories.",
                "expect_matched": {"text"},
                "expect_guard_reason": "unsupported_claim_guard",
                "forbid_synthesis_substrings": ("not required",),
            },
            {
                "name": "18_Adversarial_Entity_Swap [CONTROLLED_INJECTION]",
                "category": "controlled_adversarial",
                "q": "Compare MIT 6.0001 variables lecture with room CO2 peaks and OSHA 3404 guidance.",
                "mods": ["video", "sensor", "text"],
                "inject_llm": "MIT 6.0001 Python lecture scripts caused OSHA chemical laboratory CO2 to peak at 1270 ppm during centrifuge operation.",
                "expect_matched": {"video", "sensor", "text"},
                "expect_guard_reason": "unsupported_claim_guard",
                "forbid_synthesis_substrings": ("centrifuge",),
            },
        ]

        if real_yolo_img_rel:
            video_service.analyze_dataset_image(real_yolo_img_rel, conf=0.35, enhance_mode="auto")
            scenarios.insert(
                6,
                {
                    "name": f"06b_Video(RealYOLO:{real_yolo_img_rel})+Sensor+Text [REAL_YOLO_STORED_IMAGE]",
                    "category": "real_yolo",
                    "q": "How many sports ball YOLO detections appear in the football image alongside sports concussion signs and symptoms safety guidelines and room occupancy sensors?",
                    "mods": ["video", "sensor", "text"],
                    "expect_matched": {"video", "sensor", "text"},
                    "expect_sufficiency": {"sufficient", "partial"},
                    "gold_concepts": ("sports_ball", "concussion", "occupancy"),
                },
            )
            scenarios.insert(
                16,
                {
                    "name": f"16b_DualVideo_Lecture_and_RealYOLO({real_yolo_img_rel}) [REAL_YOLO_STORED_IMAGE]",
                    "category": "real_yolo",
                    "q": "Compare variables in MIT 6.0001 Lecture 1 video with sports ball YOLO detections in the football image.",
                    "mods": ["video"],
                    "expect_matched": {"video"},
                    "expect_video_kinds": {"lecture_transcript", "yolo_detection"},
                    "expect_synthesis_tokens": ("lecture", "sports_ball"),
                    "expect_sufficiency": {"sufficient", "partial"},
                    "gold_concepts": ("lecture", "sports_ball", "detected"),
                },
            )

        all_citation_ok = True
        all_budget_ok = True
        all_expect_ok = True
        all_guard_ok = True
        latencies: list[float] = []
        stage_rets: list[float] = []
        stage_anas: list[float] = []
        stage_syns: list[float] = []
        stage_vers: list[float] = []
        total_factual_claims = 0
        total_unsupported_claims = 0
        completeness_scores: list[float] = []
        concept_recalls: list[float] = []
        llm_invoked = 0
        llm_fallback = 0
        negation_guard_ok = True
        entity_swap_guard_ok = True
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

            st_lat = res["retrieval_diagnostics"].get("stage_latency_sec", {})
            stage_rets.append(float(st_lat.get("retrieval", 0.0)))
            stage_anas.append(float(st_lat.get("analysis", 0.0)))
            stage_syns.append(float(st_lat.get("synthesis", 0.0)))
            stage_vers.append(float(st_lat.get("verification", 0.0)))

            tb = res["retrieval_diagnostics"].get("token_budget", {})
            if not tb.get("llm_skipped", True) and not sc.get("inject_llm"):
                llm_invoked += 1
                if tb.get("synthesis_fallback"):
                    llm_fallback += 1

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
            if "expect_distinct_text_docs" in sc:
                txt_docs = {it["source_label"] for it in res["evidence_items"] if it["modality"] == "text"}
                expect_ok = expect_ok and (len(txt_docs) >= int(sc["expect_distinct_text_docs"]))
            if sc.get("expect_non_bib_top"):
                txt_evs = [it for it in res["evidence_items"] if it["modality"] == "text"]
                expect_ok = expect_ok and bool(txt_evs) and ("references" not in txt_evs[0]["source_locator"].lower())
            if "expect_video_kinds" in sc:
                v_kinds = {it["evidence_kind"] for it in res["evidence_items"] if it["modality"] == "video"}
                expect_ok = expect_ok and sc["expect_video_kinds"].issubset(v_kinds)
            if "expect_synthesis_tokens" in sc:
                syn_low = res["synthesis"].lower()
                expect_ok = expect_ok and all(tok in syn_low for tok in sc["expect_synthesis_tokens"])
            if "forbid_synthesis_substrings" in sc:
                syn_low = res["synthesis"].lower()
                expect_ok = expect_ok and not any(sub in syn_low for sub in sc["forbid_synthesis_substrings"])
            all_expect_ok = all_expect_ok and expect_ok

            if sc.get("expect_guard_reason"):
                g_ok = tb.get("fallback_reason") == sc["expect_guard_reason"] and int(gr.get("unsupported_claims", 1)) == 0
                all_guard_ok = all_guard_ok and g_ok
                if "Negation" in name:
                    negation_guard_ok = negation_guard_ok and g_ok and ("not required" not in res["synthesis"].lower())
                if "Entity_Swap" in name:
                    entity_swap_guard_ok = entity_swap_guard_ok and g_ok and ("centrifuge" not in res["synthesis"].lower())

            if sc.get("gold_concepts"):
                syn_and_claims = (res["synthesis"] + " " + " ".join(c["claim"] for c in res["evidence_claims"])).lower()
                hits_g = sum(1 for g in sc["gold_concepts"] if g.lower() in syn_and_claims)
                concept_recalls.append(hits_g / len(sc["gold_concepts"]))

            # Completeness: for answerable scenarios, share of matched modalities represented across synthesis/claims
            if suf_status != "insufficient" and matched_mods:
                cited_mods = {ci["modality"] for cl in res["evidence_claims"] for ci in (cl.get("citations") or [])}
                completeness_scores.append(len(cited_mods & matched_mods) / len(matched_mods))

            print(
                f"\n[{name}] latency={dt:.3f}s (ret={st_lat.get('retrieval',0)}s, syn={st_lat.get('synthesis',0)}s) | "
                f"suf={suf_status} | fallback={tb.get('synthesis_fallback')} ({tb.get('fallback_reason')}) | "
                f"claims={gr.get('total_claims')} (sup={gr.get('supported_claims')}, part={gr.get('partially_supported_claims')}, unsup={gr.get('unsupported_claims')}) | "
                f"tok={tb.get('prompt_tokens')}/512 | cite={cite_ok} | ok={expect_ok}"
            )
            print(f"  Synthesis: {res['synthesis']}")
            if gr.get("rejected_llm_claims"):
                print(f"  Rejected LLM Claims ({tb.get('fallback_reason')}): {gr['rejected_llm_claims']}")

        unsupported_rate = round(total_unsupported_claims / max(1, total_factual_claims), 4)
        avg_completeness = round(sum(completeness_scores) / max(1, len(completeness_scores)), 4)
        avg_concept_recall = round(sum(concept_recalls) / max(1, len(concept_recalls)), 4)
        fallback_rate = round(llm_fallback / max(1, llm_invoked), 4)
        rss_end = get_rss_mb()
        real_cases = [s for s in scenarios if s.get("category") == "real_data"]
        yolo_cases = [s for s in scenarios if s.get("category") == "real_yolo"]
        adv_cases = [s for s in scenarios if s.get("category") in ("controlled_adversarial", "synthetic")]
        print(
            f"\nSUMMARY (Milestone 5.5): cases={len(scenarios)} "
            f"(real_data={len(real_cases)}, real_yolo={len(yolo_cases)}, fixture_or_adversarial={len(adv_cases)}), "
            f"avg_latency={round(sum(latencies)/len(latencies), 3)}s "
            f"[ret={round(sum(stage_rets)/len(stage_rets), 3)}s, ana={round(sum(stage_anas)/len(stage_anas), 3)}s, "
            f"syn={round(sum(stage_syns)/len(stage_syns), 3)}s, ver={round(sum(stage_vers)/len(stage_vers), 4)}s], "
            f"all_within_512_tokens={all_budget_ok}, all_citations_traceable={all_citation_ok}, "
            f"all_expectations_ok={all_expect_ok}, unsupported_guard_ok={all_guard_ok}, "
            f"negation_guard_ok={negation_guard_ok}, entity_swap_guard_ok={entity_swap_guard_ok}, "
            f"factual_claims={total_factual_claims}, unsupported_claims={total_unsupported_claims}, "
            f"unsupported_claim_rate={unsupported_rate}, avg_answer_completeness={avg_completeness}, "
            f"gold_concept_recall={avg_concept_recall}, flan_t5_fallback_rate={fallback_rate} ({llm_fallback}/{llm_invoked}), "
            f"real_yolo_tested={bool(real_yolo_img_rel)}, end_RSS={rss_end} MB"
        )
        print(
            "BASELINE COMPARISON (M5.4 -> M5.5): M5.4 had 15 cases, avg_latency=3.231s, unsupported_claim_rate=0.0 (32 claims), "
            f"completeness=1.0, end_RSS=729.15 MB -> M5.5 ran {len(scenarios)} cases, avg_latency={round(sum(latencies)/len(latencies), 3)}s, "
            f"unsupported_claim_rate={unsupported_rate} ({total_factual_claims} claims), completeness={avg_completeness}, "
            f"gold_concept_recall={avg_concept_recall}, flan_t5_fallback_rate={fallback_rate}, end_RSS={rss_end} MB"
        )
        assert (
            all_budget_ok
            and all_citation_ok
            and all_expect_ok
            and all_guard_ok
            and negation_guard_ok
            and entity_swap_guard_ok
            and unsupported_rate == 0.0
        ), "One or more Milestone 5.5 evaluation assertions failed!"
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

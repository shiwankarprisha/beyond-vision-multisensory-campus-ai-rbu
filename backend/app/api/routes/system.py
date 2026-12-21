"""System routes: health, overview, global search, and settings."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.core.state import (
    get_cross_modal_history,
    get_recent_activity,
    get_settings,
    update_settings,
)
from app.models.schemas import SettingsPayload
from app.services import (
    audio_service,
    auth_service,
    cross_modal_service,
    sensor_service,
    text_service,
    video_service,
)

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Beyond Vision — Multi-Sensory Campus AI",
    }


@router.get("/settings", dependencies=[Depends(auth_service.require_authenticated_user)])
def read_settings():
    return get_settings()


@router.post("/settings", dependencies=[Depends(auth_service.require_authenticated_user)])
def write_settings(payload: SettingsPayload):
    return update_settings(payload.model_dump())


@router.get("/overview", dependencies=[Depends(auth_service.require_authenticated_user)])
def overview():
    aud = audio_service.get_overview()
    vid = video_service.get_overview()
    txt = text_service.get_overview()
    sen = sensor_service.get_overview()

    wer_best = (
        f"{min(w['wer_percent'] for w in aud['wer_evaluations'])}%"
        if aud["wer_evaluations"]
        else "N/A"
    )
    qa_recall = txt["evaluation_summary"].get("qa", {}).get("recall_at_5", 1.0)
    map50 = vid["yolo_metrics"].get("final_metrics", {}).get("mAP50", 0.0)
    ppe_available = bool(vid.get("models", {}).get("ppe_weights_present"))
    ppe_eval_images = int(vid.get("counts", {}).get("ppe_eval_images", 0))
    ppe_checkpoint_note = str(vid.get("models", {}).get("ppe_checkpoint_note", ""))
    ppe_eval_summary = (vid.get("ppe_metrics") or {}).get("evaluation") or {}
    ppe_val_map50 = (ppe_eval_summary.get("val_overall") or {}).get("mAP50")
    ppe_test_map50 = (ppe_eval_summary.get("test_overall") or {}).get("mAP50")
    sen_acc = sen["evaluation"].get("accuracy", 0.0)

    total_uploaded = (
        sum(1 for r in aud["recordings"] if r["category"] == "Uploaded")
        + vid["counts"]["uploaded_videos"]
        + txt["counts"]["uploaded_documents"]
        + max(0, len(sen["available_datasets"]) - 1)
    )

    total_dataset_items = (
        aud["counts"]["raw_audio_files"]
        + vid["counts"]["yolo_dataset_images"]
        + ppe_eval_images
        + vid["counts"]["processed_lectures"]
        + txt["counts"]["dataset_documents"]
        + 1
    )
    total_artifacts = (
        aud["counts"]["transcripts"]
        + aud["counts"]["summaries"]
        + vid["counts"]["processed_lectures"]
        + vid["counts"]["extracted_frames_runtime"]
        + txt["counts"]["total_indexed_chunks"]
        + sen["counts"]["total_records"]
    )

    available_models = [
        {"name": "OpenAI Whisper (small)", "role": "Speech-to-text transcription", "modality": "Audio"},
        {"name": "TF-IDF + MiniLM Audio QA", "role": "Topic extraction & timestamped Q&A", "modality": "Audio"},
        {"name": "YOLOv11n Sports (best.pt)", "role": "Sports object detection (person, skateboard, sports_ball)", "modality": "Video"},
    ]
    if ppe_available:
        val_txt = f"{ppe_val_map50 * 100:.1f}%" if isinstance(ppe_val_map50, (int, float)) else "N/A"
        test_txt = f"{ppe_test_map50 * 100:.1f}%" if isinstance(ppe_test_map50, (int, float)) else "N/A"
        available_models.append(
            {
                "name": "YOLOv11n Lab PPE (Epoch 15 Experimental)",
                "role": (
                    f"Experimental PPE detection (val {val_txt}, test {test_txt} mAP50; "
                    "No Gloves has 0 unseen eval targets; advisory only)"
                ),
                "modality": "Video",
            }
        )
    available_models.extend(
        [
            {"name": "MIT Lecture FAISS + MiniLM", "role": "Lecture video transcript retrieval", "modality": "Video"},
            {"name": "BAAI/bge-small-en-v1.5 + FAISS", "role": "Dense semantic chunk retrieval (201+ chunks)", "modality": "Text"},
            {"name": "FLAN-T5-small / Qwen2.5 RAG", "role": "Grounded Q&A, Map-Reduce summary & cross-doc reasoning", "modality": "Text"},
            {"name": "Random Forest (occupancy_rf.pkl)", "role": "Room occupancy & people count prediction", "modality": "Sensor"},
        ]
    )

    return {
        "modalities": {
            "audio": {
                "status": "active",
                "recordings": aud["counts"]["total_audio_files"],
                "transcripts": aud["counts"]["transcripts"],
                "summaries": aud["counts"]["summaries"],
                "model": "Whisper small + TF-IDF/MiniLM",
                "wer_best": wer_best,
            },
            "video": {
                "status": "active",
                "lectures": vid["counts"]["processed_lectures"],
                "analyses_run": vid["counts"]["yolo_analyses_run"],
                "yolo_images": vid["counts"]["yolo_dataset_images"],
                "ppe_available": ppe_available,
                "ppe_eval_images": ppe_eval_images,
                "ppe_checkpoint_note": ppe_checkpoint_note,
                "ppe_val_map50": ppe_val_map50,
                "ppe_test_map50": ppe_test_map50,
                "ppe_metrics": ppe_eval_summary,
                "model": (
                    "Sports + Lab PPE (Ep15 Exp.) YOLOv11n & Lecture FAISS"
                    if ppe_available
                    else "YOLOv11n (best.pt) + Lecture FAISS"
                ),
                "map50": map50,
                "sports_map50": map50,
            },
            "text": {
                "status": "active",
                "documents": txt["counts"]["total_documents"],
                "chunks": txt["counts"]["total_indexed_chunks"],
                "model": "BAAI/bge-small-en-v1.5 + FAISS",
                "recall_at_5": qa_recall,
            },
            "sensor": {
                "status": "active",
                "records": sen["counts"]["total_records"],
                "anomalies": sen["counts"]["anomaly_categories_triggered"],
                "model": "Random Forest (occupancy_rf.pkl)",
                "accuracy": sen_acc,
            },
        },
        "counts": {
            "total_dataset_items": total_dataset_items,
            "total_uploaded_files": total_uploaded,
            "total_processed_artifacts": total_artifacts,
        },
        "available_models": available_models,
        "cross_modal_history_count": len(get_cross_modal_history()),
        "recent_activity": get_recent_activity(20),
        "settings_status": {
            "persisted": True,
            "wired_to_inference": False,
            "note": (
                "Saved settings are persisted locally only; whisper_model, yolo_confidence, "
                "video_frame_interval_s, and text_top_k remain isolated from inference defaults in this prototype."
            ),
        },
    }


@router.get("/search", dependencies=[Depends(auth_service.require_authenticated_user)])
def global_search(q: str = Query(..., min_length=2)):
    audio_hits = [
        {**h, "source_type": "transcript"}
        for h in audio_service.search_audio_transcripts(q, top_k=3)
    ]
    video_lecture_hits = [
        {**h, "source_type": "transcript"}
        for h in video_service.retrieve_lecture_chunks(q, k=3)
    ]
    video_detection_hits = [
        {**h, "source_type": "video_detection"}
        for h in video_service.search_yolo_analyses(q, top_k=3)
    ]
    text_hits = [
        {**h, "source_type": "indexed_document"}
        for h in text_service.search_chunks(
            q,
            top_k=3,
            min_score=text_service.TEXT_DENSE_MIN_SCORE,
            diverse=True,
        )
    ]

    sensor_hits: list[dict] = []
    sensor_ev = sensor_service.get_cross_modal_evidence()
    if sensor_ev.get("available"):
        for item in cross_modal_service._select_sensor_evidence_items(q, sensor_ev)[:3]:
            d = item.to_dict()
            sensor_hits.append(
                {
                    "source_label": d["source_label"],
                    "source_locator": d["source_locator"],
                    "evidence_kind": d["evidence_kind"],
                    "source_type": "dataset_statistic",
                    "excerpt": d["excerpt"],
                    "score": d["score"],
                    "score_type": d["score_type"],
                    "scope_note": "Historical UCI dataset aggregate/record (not live telemetry; unsynchronized across modules).",
                }
            )

    return {
        "query": q,
        "audio": audio_hits,
        "video": video_lecture_hits,
        "video_detections": video_detection_hits,
        "text": text_hits,
        "sensor": sensor_hits,
        "provenance_note": (
            "Results are retrieved separately across independent Campus AI datasets and runtime artifacts; "
            "records are not live or temporally synchronized across modalities."
        ),
    }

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
from app.services import audio_service, auth_service, sensor_service, text_service, video_service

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
        {"name": "YOLOv11n (best.pt)", "role": "Sports object detection (person, skateboard, sports_ball)", "modality": "Video"},
        {"name": "MIT Lecture FAISS + MiniLM", "role": "Lecture video transcript retrieval", "modality": "Video"},
        {"name": "BAAI/bge-small-en-v1.5 + FAISS", "role": "Dense semantic chunk retrieval (201+ chunks)", "modality": "Text"},
        {"name": "FLAN-T5-small / Qwen2.5 RAG", "role": "Grounded Q&A, Map-Reduce summary & cross-doc reasoning", "modality": "Text"},
        {"name": "Random Forest (occupancy_rf.pkl)", "role": "Room occupancy & people count prediction", "modality": "Sensor"},
    ]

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
                "model": "YOLOv11n (best.pt) + Lecture FAISS",
                "map50": map50,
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
    }


@router.get("/search", dependencies=[Depends(auth_service.require_authenticated_user)])
def global_search(q: str = Query(..., min_length=2)):
    return {
        "query": q,
        "audio": audio_service.search_audio_transcripts(q, top_k=3),
        "video": video_service.retrieve_lecture_chunks(q, k=3),
        "text": text_service.search_chunks(q, top_k=3),
    }

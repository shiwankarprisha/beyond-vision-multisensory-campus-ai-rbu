"""Video Intelligence service wrapping YOLOv11n sports detection & MIT Lecture Video RAG."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from app.core.config import (
    VIDEO_MODULE_DIR,
    VIDEO_UPLOAD_DIR,
    YOLO_FRAMES_DIR,
)
from app.core.state import (
    add_video_analysis,
    get_shared_minilm,
    get_video_analyses,
    log_activity,
)
from app.services import vision_enhance_service
from app.utils.file_validation import save_validated_upload

LECTURE_SYS_DIR = VIDEO_MODULE_DIR / "lecture_system"
YOLO_RUN_DIR = VIDEO_MODULE_DIR / "runs" / "detect" / "BeyondVision" / "sports_detection"
YOLO_WEIGHTS = YOLO_RUN_DIR / "weights" / "best.pt"
YOLO_RESULTS_CSV = YOLO_RUN_DIR / "results.csv"

_YOLO_CACHE: dict[str, Any] = {}
_LECTURE_INDEX_CACHE: dict[str, Any] = {}


def _fmt_time(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, sec_rem = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec_rem:02d}" if h else f"{m:02d}:{sec_rem:02d}"


def _parse_yolo_metrics() -> dict[str, Any]:
    if not YOLO_RESULTS_CSV.exists():
        return {"final_metrics": {}, "history": []}

    history: list[dict[str, Any]] = []
    with YOLO_RESULTS_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k}
            try:
                history.append(
                    {
                        "epoch": int(float(cleaned.get("epoch", 0))),
                        "precision": round(float(cleaned.get("metrics/precision(B)", 0)), 4),
                        "recall": round(float(cleaned.get("metrics/recall(B)", 0)), 4),
                        "mAP50": round(float(cleaned.get("metrics/mAP50(B)", 0)), 4),
                        "mAP50_95": round(float(cleaned.get("metrics/mAP50-95(B)", 0)), 4),
                    }
                )
            except ValueError:
                continue

    final_metrics = history[-1] if history else {}
    return {"final_metrics": final_metrics, "history": history}


def _list_yolo_sample_images(limit: int = 36) -> tuple[int, list[dict[str, Any]]]:
    img_root = VIDEO_MODULE_DIR / "dataset" / "images"
    if not img_root.exists():
        return 0, []

    total_count = sum(
        1
        for p in img_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    samples: list[dict[str, Any]] = []
    for split in ("test", "val"):
        split_dir = img_root / split
        if not split_dir.exists():
            continue
        for p in sorted(split_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rel = f"{split}/{p.name}"
                samples.append(
                    {
                        "rel_path": rel,
                        "split": split,
                        "name": p.name,
                        "url": f"/media/yolo_dataset/{split}/{p.name}",
                    }
                )
                if len(samples) >= limit:
                    return total_count, samples
    return total_count, samples


def _list_evaluation_artifacts() -> list[dict[str, str]]:
    artifacts: list[dict[str, str]] = []
    wanted = [
        ("Training Curves (results.png)", YOLO_RUN_DIR / "results.png", "sports_detection/results.png"),
        ("Confusion Matrix", YOLO_RUN_DIR / "confusion_matrix.png", "sports_detection/confusion_matrix.png"),
        ("PR Curve", YOLO_RUN_DIR / "BoxPR_curve.png", "sports_detection/BoxPR_curve.png"),
        ("F1 Curve", YOLO_RUN_DIR / "BoxF1_curve.png", "sports_detection/BoxF1_curve.png"),
        ("Validation Batch Predictions", YOLO_RUN_DIR / "val_batch0_pred.jpg", "sports_detection/val_batch0_pred.jpg"),
        ("Labels Distribution", YOLO_RUN_DIR / "labels.jpg", "sports_detection/labels.jpg"),
    ]
    for title, path, rel_url in wanted:
        if path.exists():
            artifacts.append({"title": title, "url": f"/media/yolo_plots/{rel_url}"})
    return artifacts


def _list_lectures() -> list[dict[str, Any]]:
    t_dir = LECTURE_SYS_DIR / "transcripts"
    c_dir = LECTURE_SYS_DIR / "chunks"
    s_dir = LECTURE_SYS_DIR / "summaries"
    if not t_dir.exists():
        return []

    lectures: list[dict[str, Any]] = []
    for tp in sorted(t_dir.glob("*.json")):
        lec_id = tp.stem
        tr = json.loads(tp.read_text(encoding="utf-8"))
        segs = tr.get("segments", [])
        duration_s = round(float(segs[-1]["end"]), 1) if segs else 0.0
        word_count = len((tr.get("text") or "").split())

        cp = c_dir / f"{lec_id}_chunks.json"
        chunk_count = len(json.loads(cp.read_text(encoding="utf-8"))) if cp.exists() else 0

        sp = s_dir / f"{lec_id}.md"
        summary_md = sp.read_text(encoding="utf-8") if sp.exists() else ""

        lectures.append(
            {
                "id": lec_id,
                "title": f"MIT 6.0001 {lec_id.replace('_', ' ')}",
                "chunk_count": chunk_count,
                "duration_s": duration_s,
                "word_count": word_count,
                "summary_markdown": summary_md,
                "transcript_segments": segs[:120],
            }
        )
    return lectures


def get_overview() -> dict[str, Any]:
    total_yolo_imgs, sample_imgs = _list_yolo_sample_images()
    lectures = _list_lectures()
    analyses = get_video_analyses()
    uploaded = [
        {"filename": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(VIDEO_UPLOAD_DIR.iterdir())
        if p.is_file()
    ]
    runtime_frames = sum(
        1 for p in YOLO_FRAMES_DIR.rglob("*.jpg") if p.is_file()
    )
    return {
        "models": {
            "yolo_weights_present": YOLO_WEIGHTS.exists(),
            "ultralytics_installed": importlib.util.find_spec("ultralytics") is not None,
            "cv2_installed": importlib.util.find_spec("cv2") is not None,
            "enhancement_ready": importlib.util.find_spec("cv2") is not None,
            "lecture_faiss_ready": (LECTURE_SYS_DIR / "vector_db" / "lectures.index").exists(),
        },
        "counts": {
            "yolo_dataset_images": total_yolo_imgs,
            "processed_lectures": len(lectures),
            "extracted_frames_runtime": runtime_frames,
            "yolo_analyses_run": len(analyses),
            "uploaded_videos": len(uploaded),
        },
        "yolo_metrics": _parse_yolo_metrics(),
        "yolo_dataset": {"sample_images": sample_imgs},
        "evaluation_artifacts": _list_evaluation_artifacts(),
        "uploaded_videos": uploaded,
        "analyses": analyses,
        "lectures": lectures,
    }


async def handle_upload(upload: UploadFile) -> dict[str, Any]:
    dest, size = await save_validated_upload(
        upload,
        dest_dir=VIDEO_UPLOAD_DIR,
        allowed_extensions={".mp4", ".avi", ".mov", ".jpg", ".jpeg", ".png"},
    )
    log_activity("video", "upload", f"Uploaded {dest.name} ({size} bytes)")
    return {"filename": dest.name, "size_bytes": size}


def _get_yolo_model():
    if importlib.util.find_spec("ultralytics") is None or importlib.util.find_spec("cv2") is None:
        raise HTTPException(
            status_code=503,
            detail="Live YOLOv11 inference requires 'ultralytics' and 'opencv-python'. Install them to run detection.",
        )
    if not YOLO_WEIGHTS.exists():
        raise HTTPException(status_code=503, detail=f"YOLO weights not found at {YOLO_WEIGHTS}")
    if "model" not in _YOLO_CACHE:
        from ultralytics import YOLO
        _YOLO_CACHE["model"] = YOLO(str(YOLO_WEIGHTS))
    return _YOLO_CACHE["model"]


def _extract_detections(result, model_names: dict[int, str]) -> list[dict[str, Any]]:
    dets: list[dict[str, Any]] = []
    if result.boxes is None:
        return dets
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf_val = round(float(box.conf[0]), 4)
        label = model_names.get(cls_id, str(cls_id))
        dets.append(
            {
                "label": label,
                "confidence": conf_val,
                "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            }
        )
    return dets


def _process_single_bgr_frame(
    model,
    cv2,
    bgr,
    analysis_id: str,
    frame_idx: int,
    timestamp: str,
    out_dir: Path,
    conf: float,
    enhance_mode: str,
    clahe: bool,
    sharpen_strength: float,
    deblur_mild: bool,
    blur_threshold: float,
    class_counts: dict[str, int],
) -> dict[str, Any]:
    """Score blur/exposure, optionally enhance a decoded frame, run YOLO, and save comparison artifacts."""
    orig_img = out_dir / f"orig_frame_{frame_idx:03d}.jpg"
    cv2.imwrite(str(orig_img), bgr)

    proc_bgr, diag = vision_enhance_service.enhance_frame(
        bgr,
        enhance_mode=enhance_mode,
        clahe=clahe,
        sharpen_strength=sharpen_strength,
        deblur_mild=deblur_mild,
        blur_threshold=blur_threshold,
    )

    enhanced_url: str | None = None
    if diag["enhancement_applied"]:
        enh_img = out_dir / f"enh_frame_{frame_idx:03d}.jpg"
        cv2.imwrite(str(enh_img), proc_bgr)
        enhanced_url = f"/media/yolo_frames/{analysis_id}/enh_frame_{frame_idx:03d}.jpg"

    res = model.predict(source=proc_bgr, conf=conf, verbose=False)[0]
    ann_img = out_dir / f"frame_{frame_idx:03d}.jpg"
    cv2.imwrite(str(ann_img), res.plot())
    dets = _extract_detections(res, model.names)
    for d in dets:
        class_counts[d["label"]] = class_counts.get(d["label"], 0) + 1

    return {
        "frame_index": frame_idx,
        "timestamp": timestamp,
        "original_url": f"/media/yolo_frames/{analysis_id}/orig_frame_{frame_idx:03d}.jpg",
        "enhanced_url": enhanced_url,
        "annotated_url": f"/media/yolo_frames/{analysis_id}/frame_{frame_idx:03d}.jpg",
        "detections": dets,
        "enhancement_applied": diag["enhancement_applied"],
        "skip_reason": diag["skip_reason"],
        "operations": diag["operations"],
        "severe_blur_warning": diag["severe_blur_warning"],
        "quality_before": diag["quality_before"],
        "quality_after": diag["quality_after"],
    }


def _summarize_enhancements(frames: list[dict[str, Any]], enhance_mode: str) -> dict[str, Any]:
    total = len(frames)
    if total == 0:
        return {"enhance_mode": enhance_mode, "frames_total": 0, "frames_enhanced": 0, "frames_skipped": 0}
    enhanced = sum(1 for f in frames if f.get("enhancement_applied"))
    blurry = sum(1 for f in frames if f.get("quality_before", {}).get("is_blurry"))
    dark = sum(1 for f in frames if f.get("quality_before", {}).get("is_dark"))
    severe = sum(1 for f in frames if f.get("severe_blur_warning"))
    avg_lap_before = round(
        sum(float(f.get("quality_before", {}).get("laplacian_var", 0.0)) for f in frames) / total,
        2,
    )
    avg_lap_after = round(
        sum(float(f.get("quality_after", {}).get("laplacian_var", 0.0)) for f in frames) / total,
        2,
    )
    return {
        "enhance_mode": enhance_mode,
        "frames_total": total,
        "frames_enhanced": enhanced,
        "frames_skipped": total - enhanced,
        "blurry_frames": blurry,
        "dark_frames": dark,
        "severe_blur_frames": severe,
        "avg_laplacian_before": avg_lap_before,
        "avg_laplacian_after": avg_lap_after,
        "note": (
            "Extracted comparison JPEGs are re-encoded frame artifacts; source uploads remain untouched. "
            "Severe blur limits semantic detail recovery."
        ),
    }


def analyze_yolo_media(
    filename: str,
    conf: float = 0.4,
    interval_s: float = 2.0,
    max_frames: int = 24,
    enhance_mode: str = "auto",
    clahe: bool = True,
    sharpen_strength: float = 0.6,
    deblur_mild: bool = False,
    blur_threshold: float = 80.0,
) -> dict[str, Any]:
    media_path = (VIDEO_UPLOAD_DIR / Path(filename).name).resolve()
    if VIDEO_UPLOAD_DIR.resolve() not in media_path.parents or not media_path.exists():
        raise HTTPException(status_code=404, detail=f"Uploaded media '{filename}' not found.")

    model = _get_yolo_model()
    import cv2

    analysis_id = f"yolo_{uuid4().hex[:8]}"
    out_dir = YOLO_FRAMES_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_out: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}

    if media_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        bgr = cv2.imread(str(media_path))
        if bgr is None:
            raise HTTPException(status_code=400, detail=f"Unable to decode image '{filename}'.")
        frames_out.append(
            _process_single_bgr_frame(
                model, cv2, bgr, analysis_id, 0, "Image", out_dir, conf,
                enhance_mode, clahe, sharpen_strength, deblur_mild, blur_threshold, class_counts,
            )
        )
    else:
        cap = cv2.VideoCapture(str(media_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail=f"Unable to open video '{filename}'.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step_frames = max(1, int(round(fps * interval_s)))
        frame_idx = 0
        saved_idx = 0
        while saved_idx < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            frames_out.append(
                _process_single_bgr_frame(
                    model, cv2, frame, analysis_id, saved_idx, _fmt_time(frame_idx / fps),
                    out_dir, conf, enhance_mode, clahe, sharpen_strength, deblur_mild,
                    blur_threshold, class_counts,
                )
            )
            saved_idx += 1
            frame_idx += step_frames
        cap.release()

    total_dets = sum(class_counts.values())
    enh_summary = _summarize_enhancements(frames_out, enhance_mode=enhance_mode)
    summary = (
        f"Processed {len(frames_out)} frame(s) at conf>={conf} "
        f"(enhance={enhance_mode}: {enh_summary['frames_enhanced']} enhanced). "
        f"Total detections: {total_dets} ({class_counts or 'none'})."
    )
    record = {
        "analysis_id": analysis_id,
        "source": media_path.name,
        "summary": summary,
        "class_counts": class_counts,
        "total_detections": total_dets,
        "enhancement_summary": enh_summary,
        "frames": frames_out,
    }
    add_video_analysis(record)
    log_activity(
        "video",
        "yolo",
        f"YOLOv11 on {media_path.name} (enhance={enhance_mode}): {total_dets} detections",
    )
    return record


def analyze_dataset_image(
    rel_path: str,
    conf: float = 0.4,
    enhance_mode: str = "auto",
    clahe: bool = True,
    sharpen_strength: float = 0.6,
    deblur_mild: bool = False,
    blur_threshold: float = 80.0,
) -> dict[str, Any]:
    img_root = (VIDEO_MODULE_DIR / "dataset" / "images").resolve()
    target = (img_root / rel_path).resolve()
    if img_root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail=f"Dataset image '{rel_path}' not found.")

    model = _get_yolo_model()
    import cv2

    bgr = cv2.imread(str(target))
    if bgr is None:
        raise HTTPException(status_code=400, detail=f"Unable to decode dataset image '{rel_path}'.")

    analysis_id = f"yolo_{uuid4().hex[:8]}"
    out_dir = YOLO_FRAMES_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    class_counts: dict[str, int] = {}
    frame_rec = _process_single_bgr_frame(
        model, cv2, bgr, analysis_id, 0, target.name, out_dir, conf,
        enhance_mode, clahe, sharpen_strength, deblur_mild, blur_threshold, class_counts,
    )
    frames_out = [frame_rec]
    total_dets = sum(class_counts.values())
    enh_summary = _summarize_enhancements(frames_out, enhance_mode=enhance_mode)

    record = {
        "analysis_id": analysis_id,
        "source": f"dataset/{rel_path}",
        "summary": (
            f"YOLOv11n on {target.name} (conf>={conf}, enhance={enhance_mode}): "
            f"{total_dets} detection(s)."
        ),
        "class_counts": class_counts,
        "total_detections": total_dets,
        "enhancement_summary": enh_summary,
        "frames": frames_out,
    }
    add_video_analysis(record)
    log_activity("video", "yolo", f"Dataset image {target.name}: {total_dets} detections")
    return record


def process_lecture_video(
    filename: str,
    clean_audio: bool = True,
    highpass_hz: int = 85,
    hum_freq_hz: int | str | None = "auto",
    denoise_mode: str = "off",
    vad_filter: bool = True,
) -> dict[str, Any]:
    video_path = VIDEO_UPLOAD_DIR / Path(filename).name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Uploaded video '{filename}' not found.")
    has_fw = importlib.util.find_spec("faster_whisper") is not None
    has_oai = importlib.util.find_spec("whisper") is not None
    if not has_fw and not has_oai:
        raise HTTPException(
            status_code=503,
            detail="Lecture video processing requires 'faster-whisper' or 'openai-whisper'. Pre-indexed MIT Lectures 1-3 are already available.",
        )
    if str(LECTURE_SYS_DIR) not in sys.path:
        sys.path.insert(0, str(LECTURE_SYS_DIR))
    from pipeline import process_video

    lecture_id = process_video(
        video_path,
        clean_audio=clean_audio,
        highpass_hz=highpass_hz,
        hum_freq_hz=hum_freq_hz,
        denoise_mode=denoise_mode,
        vad_filter=vad_filter,
    )
    log_activity(
        "video",
        "process_lecture",
        f"Indexed lecture video '{lecture_id}' (clean_audio={clean_audio}, hum={hum_freq_hz}Hz, vad={vad_filter})",
    )
    return {"lecture_id": lecture_id, "status": "ok"}


VIDEO_LECTURE_DENSE_MIN_SCORE = 0.37
VIDEO_LECTURE_TFIDF_MIN_SCORE = 0.18
YOLO_METADATA_MIN_SCORE = 0.20


def retrieve_lecture_chunks(
    question: str,
    k: int = 5,
    lecture: str | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Query MIT Lecture Video chunks via FAISS/MiniLM or calibrated TF-IDF fallback."""
    c_dir = LECTURE_SYS_DIR / "chunks"
    if not c_dir.exists() or not question.strip():
        return []

    # Try FAISS + cached shared MiniLM first (avoids re-parsing *_chunks.json on every query)
    idx_path = LECTURE_SYS_DIR / "vector_db" / "lectures.index"
    meta_path = LECTURE_SYS_DIR / "vector_db" / "metadata.json"
    if idx_path.exists() and meta_path.exists():
        try:
            import faiss

            if "index" not in _LECTURE_INDEX_CACHE:
                _LECTURE_INDEX_CACHE["index"] = faiss.read_index(str(idx_path))
                _LECTURE_INDEX_CACHE["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
            if "model" not in _LECTURE_INDEX_CACHE:
                _LECTURE_INDEX_CACHE["model"] = get_shared_minilm(local_files_only=True)

            q_vec = _LECTURE_INDEX_CACHE["model"].encode(
                [question], normalize_embeddings=True
            ).astype("float32")
            index = _LECTURE_INDEX_CACHE["index"]
            meta = _LECTURE_INDEX_CACHE["meta"]
            cutoff = VIDEO_LECTURE_DENSE_MIN_SCORE if min_score is None else float(min_score)
            scores, ids = index.search(q_vec, index.ntotal if lecture else min(k * 3, index.ntotal))
            hits: list[dict[str, Any]] = []
            for sc, idx in zip(scores[0], ids[0]):
                if idx < 0:
                    continue
                if float(sc) < cutoff:
                    continue
                c = meta[int(idx)]
                if lecture and lecture.lower() not in c.get("lecture", "").lower():
                    continue
                hits.append(
                    {
                        **c,
                        "title": c.get("lecture", "Lecture"),
                        "time_range": f"{_fmt_time(c['start'])} - {_fmt_time(c['end'])}",
                        "score": round(float(sc), 3),
                        "score_type": "dense_minilm_cosine",
                    }
                )
                if len(hits) >= k:
                    break
            return hits
        except Exception:
            pass

    all_chunks: list[dict[str, Any]] = []
    for cp in sorted(c_dir.glob("*_chunks.json")):
        for item in json.loads(cp.read_text(encoding="utf-8")):
            if lecture and lecture.lower() not in item.get("lecture", "").lower():
                continue
            all_chunks.append(item)

    if not all_chunks:
        return []

    # Reliable TF-IDF fallback over lecture chunks if MiniLM isn't cached
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform([c["text"] for c in all_chunks])
    sims = cosine_similarity(vec.transform([question]), mat).ravel()
    cutoff = VIDEO_LECTURE_TFIDF_MIN_SCORE if min_score is None else float(min_score)
    ranked = sims.argsort()[::-1][:k]
    return [
        {
            **all_chunks[int(i)],
            "title": all_chunks[int(i)].get("lecture", "Lecture"),
            "time_range": f"{_fmt_time(all_chunks[int(i)]['start'])} - {_fmt_time(all_chunks[int(i)]['end'])}",
            "score": round(float(sims[int(i)]), 3),
            "score_type": "tfidf_cosine",
        }
        for i in ranked
        if float(sims[int(i)]) >= cutoff
    ]


def search_yolo_analyses(
    query: str,
    top_k: int = 3,
    min_score: float = YOLO_METADATA_MIN_SCORE,
) -> list[dict[str, Any]]:
    """Read-only search over persisted YOLOv11n analyses preserving detection labels, confidences, and frame locators."""
    import re
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    analyses = get_video_analyses()
    if not analyses or not query.strip():
        return []

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9_]+", query.lower())
        if len(tok) >= 2 and tok not in ENGLISH_STOP_WORDS
    }
    if not q_tokens:
        return []

    # Separate explicit detection-intent queries from broad visual/campus terms to avoid false positives
    detection_intent_tokens = {
        "yolo", "detect", "detected", "detection", "detections", "object", "objects", "bounding",
    }
    visual_domain_tokens = {
        "video", "frame", "frames", "image", "visual", "sports", "person", "people",
        "crowd", "occupied", "occupancy", "activity", "skateboard", "football", "ball",
        "ppe", "helmet", "goggles", "gloves", "coat",
    }
    generic_overlap_stop = {"clip", "analysis", "campus", "lab", "blur", "blurry", "image", "images", "frame", "frames", "video", "detected", "detect", "detections"}

    label_synonyms = {
        "person": {"person", "people", "human", "humans", "pedestrian", "player", "players", "athlete", "athletes", "worker", "workers", "student", "students"},
        "sports_ball": {"sports_ball", "ball", "balls", "football", "soccer", "basketball"},
        "skateboard": {"skateboard", "skateboards", "skater", "skating"},
        "bicycle": {"bicycle", "bike", "bikes", "cycling"},
        "backpack": {"backpack", "bag", "bags"},
        "bottle": {"bottle", "bottles", "container"},
        "chair": {"chair", "chairs", "seat", "seats"},
        "laptop": {"laptop", "laptops", "computer"},
    }

    scored: list[dict[str, Any]] = []
    for an in analyses:
        source = str(an.get("source") or "")
        summary = str(an.get("summary") or "")
        class_counts = an.get("class_counts") or {}
        frames = an.get("frames") or []
        enh = an.get("enhancement_summary") or {}
        timestamps = [str(f.get("timestamp", "")) for f in frames if f.get("timestamp")]
        frame_refs = [
            str(f.get("annotated_url") or f.get("enhanced_url") or f.get("original_url"))
            for f in frames
            if f.get("annotated_url") or f.get("enhanced_url") or f.get("original_url")
        ]
        severe_blur = int(enh.get("severe_blur_frames") or 0)
        enhanced_n = int(enh.get("frames_enhanced") or 0)

        # Aggregate actual stored confidence values without fabricating missing scores
        conf_by_cls: dict[str, list[float]] = {}
        detections_preview: list[dict[str, Any]] = []
        for f in frames:
            f_idx = f.get("frame_index")
            f_ts = f.get("timestamp")
            for d in f.get("detections", []) or []:
                lbl = str(d.get("label", "")).strip()
                if not lbl:
                    continue
                c_val = d.get("confidence")
                if isinstance(c_val, (int, float)):
                    conf_by_cls.setdefault(lbl, []).append(float(c_val))
                if len(detections_preview) < 8:
                    preview_item: dict[str, Any] = {
                        "label": lbl,
                        "frame_index": f_idx,
                        "timestamp": f_ts,
                    }
                    if isinstance(c_val, (int, float)):
                        preview_item["confidence"] = round(float(c_val), 4)
                    detections_preview.append(preview_item)

        class_confidences: dict[str, dict[str, Any]] = {}
        for lbl, count_val in sorted(class_counts.items()):
            vals = conf_by_cls.get(lbl, [])
            entry: dict[str, Any] = {"count": int(count_val)}
            if vals:
                entry["mean_conf"] = round(sum(vals) / len(vals), 4)
                entry["max_conf"] = round(max(vals), 4)
            class_confidences[str(lbl)] = entry

        label_tokens: set[str] = set()
        for lbl in class_counts.keys():
            low_lbl = str(lbl).lower()
            label_tokens.add(low_lbl)
            label_tokens.update(tok for tok in low_lbl.split("_") if tok)
            label_tokens.update(label_synonyms.get(low_lbl, set()))

        corpus_text = " ".join([
            source.replace("_", " ").replace(".", " ").replace("/", " "),
            summary,
            " ".join(f"{k} {v}" for k, v in class_counts.items()),
            " ".join(str(d.get("label", "")) for f in frames for d in f.get("detections", [])),
        ])
        doc_tokens = set(re.findall(r"[a-z0-9_]+", corpus_text.lower())) | label_tokens

        overlap = q_tokens & doc_tokens
        specific_overlap = overlap - generic_overlap_stop
        det_intent = q_tokens & detection_intent_tokens
        visual_hits = q_tokens & visual_domain_tokens
        label_hits = q_tokens & label_tokens

        # Require genuine entity/label overlap OR explicit YOLO/object detection intent
        if not specific_overlap and not label_hits and not (det_intent and ("yolo" in det_intent or bool(q_tokens & {"video", "image", "frame", "frames", "clip", "analysis"}))):
            continue

        token_cov = len(overlap) / max(1, min(len(q_tokens), 5))
        label_boost = 0.25 if label_hits else 0.0
        intent_boost = 0.15 if (det_intent and (specific_overlap or label_hits)) else (0.22 if len(det_intent) >= 1 and ("yolo" in det_intent or len(visual_hits) >= 1) else 0.0)
        score = min(1.0, round(0.65 * token_cov + label_boost + intent_boost, 3))
        if score < min_score:
            continue

        class_parts: list[str] = []
        for k, v in sorted(class_counts.items()):
            cc = class_confidences.get(str(k), {})
            if "max_conf" in cc and "mean_conf" in cc:
                class_parts.append(f"{k}: {v} (max {cc['max_conf'] * 100:.0f}%, avg {cc['mean_conf'] * 100:.0f}%)")
            else:
                class_parts.append(f"{k}: {v}")
        counts_str = ", ".join(class_parts) or "no objects detected"
        t_range = f"{timestamps[0]} -> {timestamps[-1]}" if len(timestamps) >= 2 else (timestamps[0] if timestamps else "N/A")
        scored.append(
            {
                "analysis_id": an.get("analysis_id", ""),
                "source": source,
                "created_at": an.get("created_at"),
                "origin": "test_fixture" if an.get("is_fixture") else "stored_yolo_analysis",
                "total_detections": int(an.get("total_detections") or 0),
                "class_counts": class_counts,
                "class_confidences": class_confidences,
                "detections_preview": detections_preview,
                "frames_sampled": len(frames),
                "frame_range": t_range,
                "frame_refs": frame_refs[:4],
                "severe_blur_frames": severe_blur,
                "frames_enhanced": enhanced_n,
                "excerpt": f"{summary} Detected classes: {counts_str} (sampled {len(frames)} frame(s); {t_range}).",
                "score": score,
                "score_type": "yolo_metadata_match",
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def ask_video(
    question: str,
    lecture: str | None = None,
    analysis_id: str | None = None,
    k: int = 5,
) -> dict[str, Any]:
    if analysis_id:
        analyses = {a["analysis_id"]: a for a in get_video_analyses()}
        an = analyses.get(analysis_id)
        if not an:
            raise HTTPException(status_code=404, detail=f"YOLO analysis '{analysis_id}' not found.")
        lines = [
            f"Source: {an['source']}",
            f"Summary: {an['summary']}",
            f"Total detections: {an['total_detections']} | Class breakdown: {an['class_counts']}",
        ]
        for fr in an.get("frames", [])[:8]:
            det_str = ", ".join(
                f"{d['label']} ({d['confidence'] * 100:.0f}%)" for d in fr.get("detections", [])
            ) or "none"
            lines.append(f"- Frame {fr['frame_index']} [{fr['timestamp']}]: {det_str}")
        log_activity("video", "ask", f"YOLO Q&A on {analysis_id}")
        return {
            "mode": "yolo_detections",
            "answer": "\n".join(lines),
            "sources": [],
        }

    hits = retrieve_lecture_chunks(question=question, k=k, lecture=lecture)
    if not hits:
        return {
            "mode": "lecture_rag",
            "answer": "No matching lecture video segments were found for this question.",
            "sources": [],
        }
    formatted = "\n\n".join(
        f"[{h['lecture']} {h['time_range']} | score={h['score']}]\n{h['text'][:420]}"
        for h in hits[:3]
    )
    log_activity("video", "ask", f"Lecture video RAG: {question[:60]}")
    return {
        "mode": "lecture_rag",
        "answer": f"Top matching MIT 6.0001 lecture video segments:\n\n{formatted}",
        "sources": hits,
    }

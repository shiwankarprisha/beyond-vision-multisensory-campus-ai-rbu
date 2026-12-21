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

PPE_YOLO_RUN_DIR = VIDEO_MODULE_DIR / "runs" / "detect" / "BeyondVision" / "ppe_detection"
PPE_YOLO_WEIGHTS = PPE_YOLO_RUN_DIR / "weights" / "best.pt"
PPE_YOLO_RESULTS_CSV = PPE_YOLO_RUN_DIR / "results.csv"
PPE_EVAL_REPORT_JSON = PPE_YOLO_RUN_DIR / "ppe_evaluation_report.json"
PPE_DATASET_DIR = VIDEO_MODULE_DIR / "ppe_dataset"
OSHA_DOCUMENT_NAME = "OSHA 3404 Laboratory Safety Guidance"

PPE_OUTCOME_DETECTED = "Detected PPE"
PPE_OUTCOME_CONCERN = "Possible PPE Concern"
PPE_OUTCOME_UNCERTAIN = "Uncertain / Insufficient Evidence"

_YOLO_CACHE: dict[str, Any] = {}
_LECTURE_INDEX_CACHE: dict[str, Any] = {}


def _fmt_time(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, sec_rem = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec_rem:02d}" if h else f"{m:02d}:{sec_rem:02d}"


def _parse_yolo_metrics(results_csv: Path = YOLO_RESULTS_CSV) -> dict[str, Any]:
    if not results_csv.exists():
        return {"final_metrics": {}, "history": []}

    history: list[dict[str, Any]] = []
    with results_csv.open("r", encoding="utf-8") as f:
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


def _list_ppe_sample_images(limit: int = 24) -> tuple[int, list[dict[str, Any]]]:
    if not PPE_DATASET_DIR.exists():
        return 0, []

    by_split: dict[str, list[dict[str, Any]]] = {"valid": [], "test": []}
    for split in ("valid", "test"):
        img_dir = PPE_DATASET_DIR / split / "images"
        if not img_dir.exists():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                by_split[split].append(
                    {
                        "rel_path": f"{split}/{p.name}",
                        "split": split,
                        "name": p.name,
                        "url": f"/media/ppe_dataset/{split}/images/{p.name}",
                    }
                )

    total_count = len(by_split["valid"]) + len(by_split["test"])
    if total_count == 0:
        return 0, []

    # Interleave valid and test so both unseen sequences appear evenly inside the limit
    samples: list[dict[str, Any]] = []
    max_len = max(len(by_split["valid"]), len(by_split["test"]))
    for i in range(max_len):
        for split in ("valid", "test"):
            if i < len(by_split[split]):
                samples.append(by_split[split][i])
                if len(samples) >= limit:
                    return total_count, samples
    return total_count, samples


def _list_ppe_evaluation_artifacts() -> list[dict[str, str]]:
    artifacts: list[dict[str, str]] = []
    # Check both SVG (Ultralytics 8.4+ curves/CM) and PNG/JPG plots actually present in ppe_detection/
    candidates = [
        ("PPE Training Curves", [PPE_YOLO_RUN_DIR / "results.png"]),
        ("PPE Labels Distribution", [PPE_YOLO_RUN_DIR / "labels.jpg"]),
        (
            "PPE Valid Confusion Matrix",
            [
                PPE_YOLO_RUN_DIR / "eval_val" / "confusion_matrix.svg",
                PPE_YOLO_RUN_DIR / "eval_val" / "confusion_matrix.png",
            ],
        ),
        (
            "PPE Test Confusion Matrix",
            [
                PPE_YOLO_RUN_DIR / "eval_test" / "confusion_matrix.svg",
                PPE_YOLO_RUN_DIR / "eval_test" / "confusion_matrix.png",
            ],
        ),
        (
            "PPE Valid PR Curve",
            [
                PPE_YOLO_RUN_DIR / "eval_val" / "BoxPR_curve.svg",
                PPE_YOLO_RUN_DIR / "eval_val" / "BoxPR_curve.png",
            ],
        ),
        (
            "PPE Test PR Curve",
            [
                PPE_YOLO_RUN_DIR / "eval_test" / "BoxPR_curve.svg",
                PPE_YOLO_RUN_DIR / "eval_test" / "BoxPR_curve.png",
            ],
        ),
        (
            "PPE Valid Batch Predictions",
            [PPE_YOLO_RUN_DIR / "eval_val" / "val_batch0_pred.jpg"],
        ),
        (
            "PPE Test Batch Predictions",
            [PPE_YOLO_RUN_DIR / "eval_test" / "val_batch0_pred.jpg"],
        ),
    ]
    for title, paths in candidates:
        for path in paths:
            if path.exists():
                rel_url = path.relative_to(PPE_YOLO_RUN_DIR.parent).as_posix()
                artifacts.append({"title": title, "url": f"/media/yolo_plots/{rel_url}"})
                break
    return artifacts


def _get_ppe_eval_summary() -> dict[str, Any]:
    if not PPE_EVAL_REPORT_JSON.exists():
        return {}
    try:
        raw = json.loads(PPE_EVAL_REPORT_JSON.read_text(encoding="utf-8"))
        val_ov = (raw.get("splits") or {}).get("val", {}).get("overall", {})
        test_ov = (raw.get("splits") or {}).get("test", {}).get("overall", {})
        return {
            "checkpoint_note": "Experimental Epoch 15 checkpoint (stopped cleanly at Epoch 16/30; best.pt from Epoch 15).",
            "training_summary": raw.get("training_summary", {}),
            "val_overall": val_ov,
            "test_overall": test_ov,
            "limitations": raw.get("explicit_limitations", []),
        }
    except Exception:
        return {}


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
    total_ppe_imgs, ppe_sample_imgs = _list_ppe_sample_images()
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
            "ppe_weights_present": PPE_YOLO_WEIGHTS.exists(),
            "ppe_checkpoint_note": (
                "Experimental Epoch 15 checkpoint (imgsz=640, default conf=0.25, raw frames). "
                "No Gloves has 0 unseen validation/test evaluation targets."
            ),
            "ultralytics_installed": importlib.util.find_spec("ultralytics") is not None,
            "cv2_installed": importlib.util.find_spec("cv2") is not None,
            "enhancement_ready": importlib.util.find_spec("cv2") is not None,
            "lecture_faiss_ready": (LECTURE_SYS_DIR / "vector_db" / "lectures.index").exists(),
        },
        "counts": {
            "yolo_dataset_images": total_yolo_imgs,
            "ppe_eval_images": total_ppe_imgs,
            "processed_lectures": len(lectures),
            "extracted_frames_runtime": runtime_frames,
            "yolo_analyses_run": len(analyses),
            "uploaded_videos": len(uploaded),
        },
        "yolo_metrics": _parse_yolo_metrics(YOLO_RESULTS_CSV),
        "ppe_metrics": {
            **_parse_yolo_metrics(PPE_YOLO_RESULTS_CSV),
            "evaluation": _get_ppe_eval_summary(),
        },
        "yolo_dataset": {"sample_images": sample_imgs},
        "ppe_dataset": {"sample_images": ppe_sample_imgs},
        "evaluation_artifacts": _list_evaluation_artifacts(),
        "ppe_evaluation_artifacts": _list_ppe_evaluation_artifacts(),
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


def _resolve_model_defaults(
    model_type: str | None,
    conf: float | None,
    enhance_mode: str | None,
) -> tuple[str, float, str]:
    mtype = (model_type or "sports").strip().lower()
    if mtype not in {"sports", "ppe"}:
        raise HTTPException(status_code=400, detail=f"Unsupported model_type '{model_type}'. Expected 'sports' or 'ppe'.")
    resolved_conf = float(conf) if conf is not None else (0.25 if mtype == "ppe" else 0.4)
    resolved_enhance = (
        enhance_mode.strip().lower()
        if enhance_mode is not None
        else ("off" if mtype == "ppe" else "auto")
    )
    return mtype, resolved_conf, resolved_enhance


def _get_yolo_model(model_type: str = "sports"):
    mtype = (model_type or "sports").strip().lower()
    if mtype not in {"sports", "ppe"}:
        raise HTTPException(status_code=400, detail=f"Unsupported model_type '{model_type}'. Expected 'sports' or 'ppe'.")
    if importlib.util.find_spec("ultralytics") is None or importlib.util.find_spec("cv2") is None:
        raise HTTPException(
            status_code=503,
            detail="Live YOLOv11 inference requires 'ultralytics' and 'opencv-python'. Install them to run detection.",
        )
    weights_path = YOLO_WEIGHTS if mtype == "sports" else PPE_YOLO_WEIGHTS
    if not weights_path.exists():
        raise HTTPException(status_code=503, detail=f"{mtype.upper()} YOLO weights not found at {weights_path}")
    if mtype not in _YOLO_CACHE:
        from ultralytics import YOLO
        _YOLO_CACHE[mtype] = YOLO(str(weights_path))
    return _YOLO_CACHE[mtype]


def _box_iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _box_containment(inner: list[float], outer: list[float]) -> float:
    """Fraction of inner box area contained inside outer Person box."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / area_inner if area_inner > 1e-6 else 0.0


def assess_ppe_frames(
    frames: list[dict[str, Any]],
    enhancement_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive advisory, class-aware 3-state PPE assessment without mutating raw detections."""
    category_specs = {
        "coat": {
            "label": "Lab Coat / Protective Clothing",
            "pos": "Lab Coat",
            "neg": "No Lab Coat",
            "pos_conf": 0.35,
            "neg_conf": 0.45,
        },
        "eye": {
            "label": "Eye / Face Protection",
            "pos": "Glasses",
            "neg": "No Glasses",
            "pos_conf": 0.25,
            "neg_conf": 0.25,
        },
        "respiratory": {
            "label": "Mask / Face Covering",
            "pos": "Mask",
            "neg": "No Mask",
            "pos_conf": 0.35,
            "neg_conf": 0.25,
        },
        "hand": {
            "label": "Hand Protection (Gloves)",
            "pos": "Gloves",
            "neg": "No Gloves",
            "pos_conf": 0.35,
            "neg_conf": 0.25,
        },
        "footwear": {
            "label": "Footwear Observation",
            "pos": "Shoes",
            "neg": None,
            "pos_conf": 0.35,
            "neg_conf": 1.0,
        },
    }

    conflict_resolutions: list[dict[str, Any]] = []
    uncertainty_warnings: list[str] = []
    unassociated_items: list[dict[str, Any]] = []
    cat_observations: dict[str, list[dict[str, Any]]] = {k: [] for k in category_specs}

    total_persons = 0
    total_non_person = 0

    for fr in frames:
        f_idx = fr.get("frame_index", 0)
        f_ts = fr.get("timestamp", str(f_idx))
        dets = fr.get("detections", []) or []
        persons = [d for d in dets if d.get("label") == "Person" and float(d.get("confidence", 0.0)) >= 0.30]
        total_persons += len(persons)

        # Associate non-Person detections with enclosing Person boxes via geometric containment
        assoc_by_person: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(persons))}
        for d in dets:
            lbl = str(d.get("label", ""))
            if lbl == "Person":
                continue
            total_non_person += 1
            d_box = d.get("bbox")
            if not persons:
                unassociated_items.append(
                    {"frame_index": f_idx, "timestamp": f_ts, "label": lbl, "confidence": d.get("confidence"), "reason": "no_person_detected"}
                )
                continue
            if not isinstance(d_box, list) or len(d_box) != 4:
                unassociated_items.append(
                    {"frame_index": f_idx, "timestamp": f_ts, "label": lbl, "confidence": d.get("confidence"), "reason": "missing_bbox"}
                )
                continue

            scores = [(_box_containment(d_box, p["bbox"]), pi) for pi, p in enumerate(persons) if isinstance(p.get("bbox"), list) and len(p["bbox"]) == 4]
            strong = [(sc, pi) for sc, pi in scores if sc >= 0.50]
            moderate = [(sc, pi) for sc, pi in scores if sc >= 0.40]
            if len(strong) == 1 and len(moderate) == 1:
                assoc_by_person[strong[0][1]].append(d)
            elif len(moderate) >= 2:
                unassociated_items.append(
                    {"frame_index": f_idx, "timestamp": f_ts, "label": lbl, "confidence": d.get("confidence"), "reason": "ambiguous_multi_person_overlap"}
                )
            else:
                unassociated_items.append(
                    {"frame_index": f_idx, "timestamp": f_ts, "label": lbl, "confidence": d.get("confidence"), "reason": "outside_person_bbox"}
                )

        # Evaluate each associated person per PPE category (without heuristic head/hand crops)
        for p_idx, p_dets in assoc_by_person.items():
            for ckey, spec in category_specs.items():
                pos_name = spec["pos"]
                neg_name = spec["neg"]
                pos_hits = [x for x in p_dets if x.get("label") == pos_name]
                neg_hits = [x for x in p_dets if neg_name and x.get("label") == neg_name]

                # Check positive vs negative conflict (overlapping IoU >= 0.50 or same-person opposition)
                if pos_hits and neg_hits:
                    max_iou = max(
                        _box_iou_xyxy(ph["bbox"], nh["bbox"])
                        for ph in pos_hits
                        for nh in neg_hits
                        if isinstance(ph.get("bbox"), list) and isinstance(nh.get("bbox"), list)
                    )
                    best_pos = max(float(x.get("confidence", 0.0)) for x in pos_hits)
                    best_neg = max(float(x.get("confidence", 0.0)) for x in neg_hits)
                    conflict_resolutions.append(
                        {
                            "frame_index": f_idx,
                            "timestamp": f_ts,
                            "person_index": p_idx,
                            "category": ckey,
                            "positive_class": pos_name,
                            "positive_max_conf": round(best_pos, 4),
                            "negative_class": neg_name,
                            "negative_max_conf": round(best_neg, 4),
                            "max_iou": round(max_iou, 3),
                            "resolution": PPE_OUTCOME_UNCERTAIN,
                            "reason": f"Conflicting {pos_name} and {neg_name} predictions on Person #{p_idx + 1}; suppressed to Uncertain.",
                        }
                    )
                    cat_observations[ckey].append(
                        {"status": PPE_OUTCOME_UNCERTAIN, "conflict": True, "max_conf": round(max(best_pos, best_neg), 4)}
                    )
                    continue

                if pos_hits:
                    best_pos = max(float(x.get("confidence", 0.0)) for x in pos_hits)
                    if best_pos >= spec["pos_conf"]:
                        cat_observations[ckey].append(
                            {"status": PPE_OUTCOME_DETECTED, "label": pos_name, "max_conf": round(best_pos, 4)}
                        )
                    else:
                        cat_observations[ckey].append(
                            {"status": PPE_OUTCOME_UNCERTAIN, "low_conf": True, "label": pos_name, "max_conf": round(best_pos, 4)}
                        )
                elif neg_hits:
                    best_neg = max(float(x.get("confidence", 0.0)) for x in neg_hits)
                    if best_neg >= spec["neg_conf"]:
                        cat_observations[ckey].append(
                            {"status": PPE_OUTCOME_CONCERN, "label": neg_name, "max_conf": round(best_neg, 4)}
                        )
                    else:
                        cat_observations[ckey].append(
                            {"status": PPE_OUTCOME_UNCERTAIN, "low_conf": True, "label": neg_name, "max_conf": round(best_neg, 4)}
                        )

    # Quality and occlusion warnings
    enh = enhancement_summary or {}
    if int(enh.get("severe_blur_frames") or 0) > 0:
        uncertainty_warnings.append(
            f"Severe blur detected in {enh['severe_blur_frames']} frame(s) (Laplacian variance < 30); small PPE visibility may be degraded."
        )
    elif int(enh.get("blurry_frames") or 0) > 0:
        uncertainty_warnings.append(
            f"Blur detected in {enh['blurry_frames']} frame(s); verify small face/eye/hand PPE manually."
        )
    if int(enh.get("dark_frames") or 0) > 0:
        uncertainty_warnings.append(
            f"Low-light conditions detected in {enh['dark_frames']} frame(s); contrast-limited PPE predictions may be uncertain."
        )
    if total_persons == 0:
        uncertainty_warnings.append(
            "No Person bounding box detected at conf >= 0.30; person-to-PPE association cannot be verified."
        )
    if unassociated_items:
        reasons = sorted({u["reason"] for u in unassociated_items})
        uncertainty_warnings.append(
            f"{len(unassociated_items)} detection(s) could not be cleanly associated with a single Person bounding box ({', '.join(reasons)}) — treated as uncertain/unworn evidence."
        )

    categories_out: dict[str, dict[str, Any]] = {}
    for ckey, spec in category_specs.items():
        obs = cat_observations[ckey]
        concerns = [o for o in obs if o["status"] == PPE_OUTCOME_CONCERN]
        detected = [o for o in obs if o["status"] == PPE_OUTCOME_DETECTED]
        uncertain = [o for o in obs if o["status"] == PPE_OUTCOME_UNCERTAIN]
        conflicts = [o for o in uncertain if o.get("conflict")]

        if conflicts and not detected:
            status = PPE_OUTCOME_UNCERTAIN
            detail = "Conflicting positive/negative PPE detections; manual visual review required."
        elif concerns and not conflicts:
            max_c = max(o["max_conf"] for o in concerns)
            status = PPE_OUTCOME_CONCERN
            if ckey == "hand":
                detail = f"Experimental {spec['neg']} detection (max {max_c * 100:.0f}%); 0 unseen validation/test targets exist for No Gloves. Requires manual verification."
            elif ckey == "respiratory":
                detail = f"Observed {spec['neg']} (max {max_c * 100:.0f}%); low benchmark recall (16% test) and does not establish whether a respirator is required."
            elif ckey == "eye":
                detail = f"Observed {spec['neg']} (max {max_c * 100:.0f}%); rimless eyewear or clear face shields can trigger false concerns."
            else:
                detail = f"Observed {spec['neg']} (max {max_c * 100:.0f}%) without conflicting {spec['pos']} overlap; verify visually."
        elif detected and not conflicts:
            max_c = max(o["max_conf"] for o in detected)
            status = PPE_OUTCOME_DETECTED
            if ckey == "footwear":
                detail = f"Shoes detected ({spec['pos']} class, max {max_c * 100:.0f}%); protective or closed-toe laboratory suitability is unverified."
            elif ckey == "respiratory":
                detail = f"Mask/face covering observed ({spec['pos']} class, max {max_c * 100:.0f}%); does not verify whether a certified respirator is required or compliant."
            elif ckey == "eye" and max_c < 0.40:
                detail = f"Glasses observed at modest confidence (max {max_c * 100:.0f}%); protective rating unverified."
            else:
                detail = f"{spec['pos']} observed associated with Person (max {max_c * 100:.0f}%); visual observation only, not compliance certification."
        elif uncertain:
            status = PPE_OUTCOME_UNCERTAIN
            detail = "Conflicting or low-confidence detection; insufficient evidence."
        else:
            status = PPE_OUTCOME_UNCERTAIN
            if total_persons == 0:
                detail = "No associated Person detected."
            elif ckey == "hand":
                detail = "No hand/glove detection associated; hands may be occluded or out of frame (absence is not a violation)."
            elif ckey == "footwear":
                detail = "No footwear detection associated; feet may be out of frame (absence is not a violation)."
            else:
                detail = f"Neither {spec['pos']} nor {spec['neg']} detected cleanly; absence of a positive detection never infers a violation."

        cat_entry: dict[str, Any] = {
            "label": spec["label"],
            "status": status,
            "detail": detail,
            "observations_count": len(obs),
        }
        if ckey == "footwear":
            cat_entry["protective_suitability_verified"] = False
        if ckey == "hand":
            cat_entry["benchmark_limitation"] = "No Gloves has 0 unseen validation/test evaluation targets; experimental only."
        categories_out[ckey] = cat_entry

    statuses = {v["status"] for v in categories_out.values()}
    if PPE_OUTCOME_CONCERN in statuses:
        overall_status = PPE_OUTCOME_CONCERN
    elif conflict_resolutions or total_persons == 0 or (total_non_person == 0):
        overall_status = PPE_OUTCOME_UNCERTAIN
    elif PPE_OUTCOME_DETECTED in statuses:
        overall_status = PPE_OUTCOME_DETECTED
    else:
        overall_status = PPE_OUTCOME_UNCERTAIN

    return {
        "advisory_only": True,
        "overall_status": overall_status,
        "summary_disclaimer": (
            "Model Observation (YOLOv11n PPE experimental Epoch 15 checkpoint): advisory visual cues only, "
            "not a safety or regulatory compliance decision. Human review is required."
        ),
        "persons_detected": total_persons,
        "categories": categories_out,
        "conflict_resolutions": conflict_resolutions,
        "unassociated_detections": unassociated_items[:12],
        "uncertainty_warnings": uncertainty_warnings,
        "limitations": [
            "Experimental Epoch 15 checkpoint (stopped early from 30 epochs; imgsz=640, default conf=0.25, raw frames).",
            "No Gloves has 0 validation and 0 test evaluation targets on unseen sequences; treat hand violation outputs as experimental.",
            "Shoes establishes shoe presence only; protective or closed-toe lab suitability is unverified.",
            "Mask establishes face covering presence only; does not verify OSHA respirator need or NIOSH certification.",
        ],
    }


def retrieve_osha_guidance_for_ppe(
    ppe_assessment: dict[str, Any],
    include_osha_guidance: bool = True,
    min_score: float = 0.35,
) -> dict[str, Any]:
    """Retrieve grounded OSHA 3404 excerpts via text_service.search_chunks() for observed PPE categories."""
    observation_note = (
        "Model Observation reflects visual YOLOv11n PPE detections only and does not establish an OSHA violation. "
        "Referenced OSHA Guidance presents verbatim excerpts from OSHA 3404 Laboratory Safety Guidance."
    )
    supervisor_disclaimer = (
        "Human supervisor verification against laboratory-specific hazard assessments and SOPs is required."
    )

    if not include_osha_guidance:
        return {
            "status": "disabled",
            "observation_vs_guidance_note": observation_note,
            "disclaimer": supervisor_disclaimer,
            "queries_used": [],
            "citations": [],
            "explanation": "OSHA guidance lookup disabled for this request.",
        }

    # Map only categories with active Detected PPE or Possible PPE Concern (never unverified footwear -> 1910.136)
    query_map = {
        "eye": "29 CFR 1910.133 eye and face protection safety goggles chemical splashes",
        "hand": "29 CFR 1910.138 hand protection chemical resistant gloves laboratory",
        "coat": "29 CFR 1910.132 laboratory coats aprons protective clothing personal protective equipment",
        "respiratory": "29 CFR 1910.134 respiratory protection respirator laboratory",
    }
    categories = ppe_assessment.get("categories", {})
    triggered = [
        (ckey, q)
        for ckey, q in query_map.items()
        if categories.get(ckey, {}).get("status") in {PPE_OUTCOME_DETECTED, PPE_OUTCOME_CONCERN}
    ]
    if not triggered:
        return {
            "status": "no_relevant_observations",
            "observation_vs_guidance_note": observation_note,
            "disclaimer": supervisor_disclaimer,
            "queries_used": [],
            "citations": [],
            "explanation": "No eye, hand, lab coat, or respiratory PPE detections met confirmation criteria to query OSHA 3404 guidance.",
        }

    try:
        from app.services import text_service

        deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
        queries_used: list[dict[str, str]] = []
        for ckey, query in triggered:
            queries_used.append({"category": ckey, "query": query})
            hits = text_service.search_chunks(query=query, top_k=5, min_score=min_score, diverse=True)
            for h in hits:
                if str(h.get("document_name", "")) != OSHA_DOCUMENT_NAME:
                    continue
                if float(h.get("score", 0.0)) < min_score:
                    continue
                key = (
                    str(h["document_name"]),
                    str(h.get("page_number", "")),
                    str(h.get("chunk_id", "")),
                )
                if key not in deduped:
                    deduped[key] = {
                        "document_name": h["document_name"],
                        "page_number": h.get("page_number"),
                        "section": h.get("section", ""),
                        "excerpt": h.get("text", h.get("excerpt", ""))[:420].replace("\n", " "),
                        "score": h.get("score"),
                        "score_type": h.get("score_type", "dense_bge_cosine"),
                        "triggered_by": [ckey],
                    }
                elif ckey not in deduped[key]["triggered_by"]:
                    deduped[key]["triggered_by"].append(ckey)

        citations = sorted(deduped.values(), key=lambda x: float(x.get("score") or 0.0), reverse=True)[:4]
        if not citations:
            return {
                "status": "no_relevant_guidance_found",
                "observation_vs_guidance_note": observation_note,
                "disclaimer": supervisor_disclaimer,
                "queries_used": queries_used,
                "citations": [],
                "explanation": f"No passages in '{OSHA_DOCUMENT_NAME}' met relevance threshold >= {min_score}.",
            }
        return {
            "status": "ok",
            "observation_vs_guidance_note": observation_note,
            "disclaimer": supervisor_disclaimer,
            "queries_used": queries_used,
            "citations": citations,
            "explanation": f"Retrieved {len(citations)} grounded excerpt(s) from '{OSHA_DOCUMENT_NAME}'.",
        }
    except Exception as exc:
        return {
            "status": "retrieval_unavailable",
            "observation_vs_guidance_note": observation_note,
            "disclaimer": supervisor_disclaimer,
            "queries_used": [{"category": c, "query": q} for c, q in triggered],
            "citations": [],
            "explanation": f"OSHA Text RAG lookup unavailable ({exc}).",
        }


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
    model_type: str = "sports",
    conf: float | None = None,
    interval_s: float = 2.0,
    max_frames: int = 24,
    enhance_mode: str | None = None,
    clahe: bool = True,
    sharpen_strength: float = 0.6,
    deblur_mild: bool = False,
    blur_threshold: float = 80.0,
    include_osha_guidance: bool = True,
) -> dict[str, Any]:
    media_path = (VIDEO_UPLOAD_DIR / Path(filename).name).resolve()
    if VIDEO_UPLOAD_DIR.resolve() not in media_path.parents or not media_path.exists():
        raise HTTPException(status_code=404, detail=f"Uploaded media '{filename}' not found.")

    mtype, resolved_conf, resolved_enhance = _resolve_model_defaults(model_type, conf, enhance_mode)
    model = _get_yolo_model() if mtype == "sports" else _get_yolo_model("ppe")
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
                model, cv2, bgr, analysis_id, 0, "Image", out_dir, resolved_conf,
                resolved_enhance, clahe, sharpen_strength, deblur_mild, blur_threshold, class_counts,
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
                    out_dir, resolved_conf, resolved_enhance, clahe, sharpen_strength, deblur_mild,
                    blur_threshold, class_counts,
                )
            )
            saved_idx += 1
            frame_idx += step_frames
        cap.release()

    total_dets = sum(class_counts.values())
    enh_summary = _summarize_enhancements(frames_out, enhance_mode=resolved_enhance)
    model_tag = "PPE YOLOv11n" if mtype == "ppe" else "YOLOv11"
    summary = (
        f"Processed {len(frames_out)} frame(s) with {model_tag} at conf>={resolved_conf} "
        f"(enhance={resolved_enhance}: {enh_summary['frames_enhanced']} enhanced). "
        f"Total detections: {total_dets} ({class_counts or 'none'})."
    )
    record: dict[str, Any] = {
        "analysis_id": analysis_id,
        "model_type": mtype,
        "source": media_path.name,
        "summary": summary,
        "class_counts": class_counts,
        "total_detections": total_dets,
        "enhancement_summary": enh_summary,
        "frames": frames_out,
    }
    if mtype == "ppe":
        ppe_assessment = assess_ppe_frames(frames_out, enh_summary)
        record["ppe_assessment"] = ppe_assessment
        record["osha_guidance"] = retrieve_osha_guidance_for_ppe(
            ppe_assessment, include_osha_guidance=include_osha_guidance
        )
    add_video_analysis(record)
    log_activity(
        "video",
        "yolo",
        f"{model_tag} on {media_path.name} (enhance={resolved_enhance}): {total_dets} detections",
    )
    return record


def analyze_dataset_image(
    rel_path: str,
    model_type: str = "sports",
    conf: float | None = None,
    enhance_mode: str | None = None,
    clahe: bool = True,
    sharpen_strength: float = 0.6,
    deblur_mild: bool = False,
    blur_threshold: float = 80.0,
    include_osha_guidance: bool = True,
) -> dict[str, Any]:
    mtype, resolved_conf, resolved_enhance = _resolve_model_defaults(model_type, conf, enhance_mode)
    if mtype == "ppe":
        img_root = PPE_DATASET_DIR.resolve()
        parts = Path(rel_path).parts
        if len(parts) == 2 and parts[0] in {"valid", "test"}:
            target = (img_root / parts[0] / "images" / parts[1]).resolve()
        else:
            target = (img_root / rel_path).resolve()
    else:
        img_root = (VIDEO_MODULE_DIR / "dataset" / "images").resolve()
        target = (img_root / rel_path).resolve()

    if img_root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail=f"Dataset image '{rel_path}' not found.")

    model = _get_yolo_model() if mtype == "sports" else _get_yolo_model("ppe")
    import cv2

    bgr = cv2.imread(str(target))
    if bgr is None:
        raise HTTPException(status_code=400, detail=f"Unable to decode dataset image '{rel_path}'.")

    analysis_id = f"yolo_{uuid4().hex[:8]}"
    out_dir = YOLO_FRAMES_DIR / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    class_counts: dict[str, int] = {}
    frame_rec = _process_single_bgr_frame(
        model, cv2, bgr, analysis_id, 0, target.name, out_dir, resolved_conf,
        resolved_enhance, clahe, sharpen_strength, deblur_mild, blur_threshold, class_counts,
    )
    frames_out = [frame_rec]
    total_dets = sum(class_counts.values())
    enh_summary = _summarize_enhancements(frames_out, enhance_mode=resolved_enhance)
    model_tag = "PPE YOLOv11n" if mtype == "ppe" else "YOLOv11n"

    record: dict[str, Any] = {
        "analysis_id": analysis_id,
        "model_type": mtype,
        "source": f"{'ppe_dataset' if mtype == 'ppe' else 'dataset'}/{rel_path}",
        "summary": (
            f"{model_tag} on {target.name} (conf>={resolved_conf}, enhance={resolved_enhance}): "
            f"{total_dets} detection(s)."
        ),
        "class_counts": class_counts,
        "total_detections": total_dets,
        "enhancement_summary": enh_summary,
        "frames": frames_out,
    }
    if mtype == "ppe":
        ppe_assessment = assess_ppe_frames(frames_out, enh_summary)
        record["ppe_assessment"] = ppe_assessment
        record["osha_guidance"] = retrieve_osha_guidance_for_ppe(
            ppe_assessment, include_osha_guidance=include_osha_guidance
        )
    add_video_analysis(record)
    log_activity("video", "yolo", f"{model_tag} dataset image {target.name}: {total_dets} detections")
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


def _count_person_detections(class_counts: dict[str, Any] | None) -> int:
    """Count Person/person detections case-insensitively across Sports and PPE YOLO schemas."""
    return sum(
        int(v)
        for k, v in (class_counts or {}).items()
        if str(k).strip().lower() == "person"
    )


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
        "ppe", "helmet", "goggles", "glasses", "eyewear", "visor", "gloves", "glove",
        "coat", "lab_coat", "mask", "respirator", "shoes", "footwear",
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
        # PPE classes & safety equivalents
        "glasses": {"glasses", "goggles", "eyewear", "safety_glasses", "eye", "protection", "ppe"},
        "no glasses": {"no_glasses", "glasses", "goggles", "eyewear", "unprotected", "eye", "ppe"},
        "gloves": {"gloves", "glove", "hand", "nitrile", "ppe"},
        "no gloves": {"no_gloves", "gloves", "glove", "bare", "hand", "hands", "ppe"},
        "lab coat": {"lab_coat", "coat", "coats", "apron", "gown", "protective", "clothing", "ppe"},
        "no lab coat": {"no_lab_coat", "lab_coat", "coat", "coats", "apron", "ppe"},
        "mask": {"mask", "masks", "respirator", "respirators", "facepiece", "ppe"},
        "no mask": {"no_mask", "mask", "masks", "respirator", "respirators", "ppe"},
        "shoes": {"shoes", "shoe", "footwear", "boots", "sneakers", "ppe"},
    }

    scored: list[dict[str, Any]] = []
    for an in analyses:
        an_model_type = str(an.get("model_type") or "sports").strip().lower()
        source = str(an.get("source") or "")
        summary = str(an.get("summary") or "")
        class_counts = an.get("class_counts") or {}
        frames = an.get("frames") or []
        enh = an.get("enhancement_summary") or {}
        ppe_ass = an.get("ppe_assessment") if isinstance(an.get("ppe_assessment"), dict) else None
        osha_ref = an.get("osha_guidance") if isinstance(an.get("osha_guidance"), dict) else None
        timestamps = [str(f.get("timestamp", "")) for f in frames if f.get("timestamp")]
        frame_refs = [
            str(f.get("annotated_url") or f.get("enhanced_url") or f.get("original_url"))
            for f in frames
            if f.get("annotated_url") or f.get("enhanced_url") or f.get("original_url")
        ]
        severe_blur = int(enh.get("severe_blur_frames") or 0)
        enhanced_n = int(enh.get("frames_enhanced") or 0)
        person_cnt = _count_person_detections(class_counts)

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
        if an_model_type == "ppe":
            label_tokens.update({"ppe", "lab", "laboratory", "safety"})
        for lbl in class_counts.keys():
            low_lbl = " ".join(str(lbl).lower().split())
            label_tokens.add(low_lbl.replace(" ", "_"))
            label_tokens.update(re.findall(r"[a-z0-9]+", low_lbl))
            label_tokens.update(label_synonyms.get(low_lbl, set()))

        ppe_extra_text = ""
        if ppe_ass:
            ppe_extra_text = " ".join(
                str(x)
                for x in [
                    ppe_ass.get("overall_status", ""),
                    *[cv.get("label", "") for cv in (ppe_ass.get("categories") or {}).values()],
                    *[cv.get("status", "") for cv in (ppe_ass.get("categories") or {}).values()],
                ]
                if x
            )

        corpus_text = " ".join([
            source.replace("_", " ").replace(".", " ").replace("/", " "),
            summary,
            an_model_type,
            ppe_extra_text,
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
        if not specific_overlap and not label_hits and not (det_intent and ("yolo" in det_intent or bool(q_tokens & {"video", "image", "frame", "frames", "clip", "analysis", "ppe"}))):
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

        if an_model_type == "ppe" and ppe_ass:
            safeguard_notes: list[str] = [
                f"Advisory PPE status: {ppe_ass.get('overall_status', PPE_OUTCOME_UNCERTAIN)} (visual observation only, not a regulatory finding)."
            ]
            if any(str(k).lower() == "shoes" for k in class_counts):
                safeguard_notes.append("Shoes detected (protective footwear suitability unverified).")
            if any(str(k).lower() == "mask" for k in class_counts):
                safeguard_notes.append("Mask observed (respirator compliance/need unverified).")
            if any(str(k).lower() == "no gloves" for k in class_counts) or (ppe_ass.get("categories") or {}).get("hand", {}).get("status") == PPE_OUTCOME_CONCERN:
                safeguard_notes.append("No Gloves is experimental with 0 unseen validation/test targets.")
            if ppe_ass.get("conflict_resolutions"):
                safeguard_notes.append(f"{len(ppe_ass['conflict_resolutions'])} conflict(s) suppressed to Uncertain.")
            if severe_blur > 0:
                safeguard_notes.append(f"Severe blur in {severe_blur} frame(s).")
            excerpt = (
                f"{summary} Raw detections: {counts_str} (sampled {len(frames)} frame(s); {t_range}). "
                + " ".join(safeguard_notes)
            )
        else:
            excerpt = f"{summary} Detected classes: {counts_str} (sampled {len(frames)} frame(s); {t_range})."

        scored.append(
            {
                "analysis_id": an.get("analysis_id", ""),
                "model_type": an_model_type,
                "person_count": person_cnt,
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
                "ppe_assessment": ppe_ass,
                "osha_guidance": osha_ref,
                "excerpt": excerpt,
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
            f"Source: {an['source']} (model_type={an.get('model_type', 'sports')})",
            f"Summary: {an['summary']}",
            f"Total detections: {an['total_detections']} | Class breakdown: {an['class_counts']}",
        ]
        for fr in an.get("frames", [])[:8]:
            det_str = ", ".join(
                f"{d['label']} ({d['confidence'] * 100:.0f}%)" for d in fr.get("detections", [])
            ) or "none"
            lines.append(f"- Frame {fr['frame_index']} [{fr['timestamp']}]: {det_str}")
        ppe_ass = an.get("ppe_assessment")
        if ppe_ass:
            lines.append(f"\nAdvisory PPE Assessment ({ppe_ass.get('overall_status', 'Uncertain / Insufficient Evidence')}):")
            lines.append(f"Disclaimer: {ppe_ass.get('summary_disclaimer', '')}")
            for ck, cv in (ppe_ass.get("categories") or {}).items():
                lines.append(f"- {cv.get('label', ck)}: {cv.get('status')} — {cv.get('detail')}")
            for w in ppe_ass.get("uncertainty_warnings", []):
                lines.append(f"- Warning: {w}")
        osha = an.get("osha_guidance")
        sources_out: list[dict[str, Any]] = []
        if osha and osha.get("citations"):
            lines.append("\nReferenced OSHA Guidance (OSHA 3404 Laboratory Safety Guidance — informational only):")
            for cit in osha["citations"]:
                lines.append(
                    f"- [Page {cit.get('page_number')} | {cit.get('section')} | score={cit.get('score')}] {cit.get('excerpt')}"
                )
            sources_out = osha["citations"]
        log_activity("video", "ask", f"YOLO Q&A on {analysis_id}")
        return {
            "mode": "yolo_detections",
            "answer": "\n".join(lines),
            "sources": sources_out,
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

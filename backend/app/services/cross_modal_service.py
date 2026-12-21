"""Cross-Modal Intelligence service (Milestones 5.1 & 5.2: normalized retrieval, deterministic analysis, and FLAN-T5 grounded synthesis)."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from app.core.state import append_cross_modal_messages, log_activity
from app.services import audio_service, sensor_service, text_service, video_service

EvidenceKind = Literal[
    "transcript_excerpt",
    "lecture_transcript",
    "yolo_detection",
    "document_chunk",
    "ocr_document_chunk",
    "recorded_measurement",
    "dataset_statistic",
    "model_prediction",
]

KindCategory = Literal[
    "Observed Data",
    "Model Prediction",
    "Document Guidance",
    "Transcript Excerpt",
]

MAX_SEQ2SEQ_ENCODER_TOKENS = 512
EVIDENCE_TOKEN_BUDGET = 400


@dataclass
class EvidenceItem:
    """Normalized evidence unit across Audio, Video, Text, and Sensor/IoT modalities."""

    modality: Literal["audio", "video", "text", "sensor"]
    evidence_kind: EvidenceKind
    source_label: str
    source_locator: str
    score: float
    score_type: str
    excerpt: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _kind_category(evidence_kind: str) -> KindCategory:
    if evidence_kind in ("recorded_measurement", "dataset_statistic"):
        return "Observed Data"
    if evidence_kind in ("yolo_detection", "model_prediction"):
        return "Model Prediction"
    if evidence_kind in ("document_chunk", "ocr_document_chunk"):
        return "Document Guidance"
    return "Transcript Excerpt"


def _select_sensor_evidence_items(question: str, sensor_ev: dict[str, Any]) -> list[EvidenceItem]:
    """Filter read-only Sensor/IoT findings against query terms, separating measurements, stats, and predictions."""
    q_low = question.lower()
    q_tokens = set(re.findall(r"[a-z0-9_]+", q_low))

    # Explicit sensor/environmental phrases that unambiguously indicate environmental or IoT telemetry
    strong_phrase_cues = (
        "air quality",
        "indoor air",
        "indoor climate",
        "indoor environment",
        "breathing air",
        "how full",
        "stuffy room",
        "threshold alert",
        "environmental reading",
        "environmental readings",
        "environmental log",
        "environmental logs",
        "ambient sound",
        "ambient noise",
        "ambient light",
        "sound level",
        "sound levels",
        "noise level",
        "noise levels",
        "light level",
        "light levels",
        "lighting level",
        "lighting brightness",
        "room lighting",
        "room noise",
        "room sound",
        "room light",
        "room air",
        "empty room",
        "room temperature",
        "room occupancy",
        "sensor occupancy",
        "room condition",
        "room conditions",
        "co2 slope",
        "co2 rise",
        "co2 spike",
        "co2 spikes",
        "co2 peak",
        "co2 peaks",
        "temperature peak",
        "temperature peaks",
    )
    has_strong_phrase = any(p in q_low for p in strong_phrase_cues)

    # Strong standalone sensor/telemetry tokens
    strong_tokens = {
        "sensor", "sensors", "iot", "co2", "ventilation",
        "temperature", "temp", "thermal", "humidity",
        "occupancy", "occupied", "pir", "lux", "anomaly", "anomalies", "uci",
    }

    # Contextual pairs: require a telemetry/ambient anchor paired with a measurable phenomenon so casual 'room'/'lab'/'people'/'sound' never false-fire
    context_anchors = {
        "indoor", "ambient", "environmental", "environment", "dataset",
        "logs", "log", "reading", "readings", "measurement", "measurements",
        "metric", "metrics", "telemetry", "sensor", "sensors", "iot",
    }
    phenomenon_tokens = {
        "air", "carbon", "heat", "warm", "cool",
        "light", "lights", "lighting", "brightness", "illumination", "dark",
        "sound", "noise", "loud", "acoustic", "quiet",
        "people", "person", "empty", "crowd", "crowded", "headcount", "motion",
        "peak", "peaks", "slope", "rise", "rising", "spike", "spikes",
    }
    has_contextual_pair = bool((q_tokens & context_anchors) and (q_tokens & phenomenon_tokens))

    rf_ctx = {"sensor", "sensors", "iot", "occupancy", "occupied", "co2", "dataset", "accuracy", "predict", "prediction", "uci", "headcount"}
    has_rf_occ_intent = ("random forest" in q_low or bool(q_tokens & {"rf"})) and bool(q_tokens & rf_ctx)

    if not (q_tokens & strong_tokens) and not has_strong_phrase and not has_contextual_pair and not has_rf_occ_intent:
        return []

    findings: list[str] = sensor_ev.get("summary_findings") or []
    stats: dict[str, Any] = sensor_ev.get("stats") or {}
    items: list[EvidenceItem] = []

    is_generic_overview = bool(
        (q_tokens & {"sensor", "sensors", "iot", "uci", "telemetry"})
        and not (
            q_tokens
            & {
                "co2", "carbon", "ventilation", "temp", "temperature", "thermal",
                "light", "lights", "lighting", "brightness", "lux", "illumination",
                "sound", "noise", "loud", "acoustic", "occupancy", "occupied",
                "empty", "people", "person", "headcount", "motion", "pir", "slope",
            }
        )
    )

    wants_co2 = bool(
        is_generic_overview
        or (q_tokens & {"co2", "carbon", "ventilation", "stuffy", "slope"})
        or ((q_tokens & {"rise", "rising", "spike", "spikes"}) and bool(q_tokens & {"co2", "sensor", "sensors", "air", "indoor"}))
        or any(p in q_low for p in ("air quality", "indoor air", "breathing air", "stuffy room", "co2 slope", "co2 rise", "co2 spike", "co2 peak"))
        or ((q_tokens & context_anchors) and ("air" in q_tokens))
    )
    wants_temp = bool(
        is_generic_overview
        or (q_tokens & {"temp", "temperature", "thermal", "heat"})
        or ((q_tokens & context_anchors) and bool(q_tokens & {"warm", "cool", "climate"}))
        or any(p in q_low for p in ("indoor climate", "room condition", "room conditions"))
    )
    wants_occ = bool(
        is_generic_overview
        or (q_tokens & {"occupied", "occupancy", "pir", "headcount", "motion"})
        or any(p in q_low for p in ("how full", "room occupancy", "sensor occupancy", "occupied rate", "empty room"))
        or ((q_tokens & {"sensor", "sensors", "iot", "dataset", "logs", "readings", "measurements", "telemetry"}) and bool(q_tokens & {"people", "person", "empty", "crowd", "crowded"}))
        or has_rf_occ_intent
    )
    wants_light = bool(
        (q_tokens & {"lux", "illumination", "brightness"})
        or any(p in q_low for p in ("ambient light", "light level", "light levels", "lighting level", "lighting brightness", "room light", "room lighting"))
        or ((q_tokens & context_anchors) and bool(q_tokens & {"light", "lights", "lighting", "dark"}))
    )
    wants_sound = bool(
        (q_tokens & {"acoustic"})
        or any(p in q_low for p in ("ambient sound", "ambient noise", "sound level", "sound levels", "noise level", "noise levels", "room noise", "room sound"))
        or ((q_tokens & context_anchors) and bool(q_tokens & {"sound", "noise", "loud", "quiet"}))
    )

    # 1) Dataset statistics
    if stats:
        matched_parts: list[str] = []
        rel_hits = 0
        if wants_occ and "occupied_rate_pct" in stats:
            matched_parts.append(f"occupied rate {stats['occupied_rate_pct']}%")
            rel_hits += 1
        if wants_co2 and isinstance(stats.get("S5_CO2"), dict):
            c = stats["S5_CO2"]
            matched_parts.append(f"CO2 mean {c['mean']} ppm (min {c['min']}, max {c['max']} ppm)")
            rel_hits += 1
        if wants_temp and isinstance(stats.get("temp_avg"), dict):
            t = stats["temp_avg"]
            matched_parts.append(f"temperature mean {t['mean']} °C (min {t['min']}, max {t['max']} °C)")
            rel_hits += 1
        if wants_light and isinstance(stats.get("light_avg"), dict):
            matched_parts.append(f"mean light {stats['light_avg']['mean']}")
            rel_hits += 1
        if wants_sound and isinstance(stats.get("sound_avg"), dict):
            matched_parts.append(f"mean sound {stats['sound_avg']['mean']}")
            rel_hits += 1

        if matched_parts:
            stat_summary = findings[0] if findings else "; ".join(matched_parts)
            date_loc = "Dataset aggregate (date range unavailable)"
            m_date = re.search(r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2})", stat_summary)
            if m_date:
                date_loc = m_date.group(1)
            items.append(
                EvidenceItem(
                    modality="sensor",
                    evidence_kind="dataset_statistic",
                    source_label="Occupancy_Estimation.csv",
                    source_locator=date_loc,
                    score=min(1.0, round(0.45 + 0.15 * rel_hits, 3)),
                    score_type="sensor_keyword_match",
                    excerpt="Dataset statistics: " + "; ".join(matched_parts) + ".",
                    metadata={
                        "stats_subset": matched_parts,
                        "date_range": date_loc,
                        "occupied_rate_pct": stats.get("occupied_rate_pct"),
                        "co2_max": (stats.get("S5_CO2") or {}).get("max"),
                        "temp_max": (stats.get("temp_avg") or {}).get("max"),
                        "light_mean": (stats.get("light_avg") or {}).get("mean"),
                        "sound_mean": (stats.get("sound_avg") or {}).get("mean"),
                        "origin": "sensor_dataset",
                        "synchronized": False,
                    },
                )
            )

    # 2) Recorded measurements (anomalies / peak timestamps) & RF model evaluation
    for f_line in findings[1:]:
        low = f_line.lower()
        if "random forest" in low:
            if has_rf_occ_intent or (q_tokens & {"model", "accuracy", "predict", "prediction", "random", "forest", "rf"} and wants_occ):
                items.append(
                    EvidenceItem(
                        modality="sensor",
                        evidence_kind="model_prediction",
                        source_label="RandomForest Occupancy Model",
                        source_locator="20% chronological test split",
                        score=0.55,
                        score_type="sensor_keyword_match",
                        excerpt=f_line,
                        metadata={"origin": "sensor_rf_evaluation", "synchronized": False},
                    )
                )
            continue

        line_tokens = set(re.findall(r"[a-z0-9_]+", low))
        overlap = q_tokens & line_tokens
        wants_co2_anom = ("co2" in low) and wants_co2
        wants_slope_anom = ("slope" in low) and (wants_co2 and bool(q_tokens & {"slope", "rise", "rising", "spike", "spikes", "rapid", "anomaly", "anomalies"}))
        wants_sound_anom = ("sound" in low) and (wants_sound or bool(q_tokens & {"anomaly", "anomalies"}))
        wants_temp_anom = ("temperature" in low or "temp" in low) and wants_temp
        wants_generic_anom = bool(q_tokens & {"anomaly", "anomalies", "sensor", "sensors", "iot"})
        if overlap or wants_co2_anom or wants_slope_anom or wants_sound_anom or wants_temp_anom or wants_generic_anom:
            # Skip non-sound/CO2 anomalies unless specifically matched (e.g. 'peak' in a temperature-only query shouldn't pull sound anomaly)
            if "sound" in low and not (wants_sound or wants_generic_anom or bool(q_tokens & {"sound", "noise", "loud", "acoustic"})):
                continue
            if "co2" in low and not (wants_co2 or wants_generic_anom):
                continue
            if ("temperature" in low or "temp" in low) and not (wants_temp or wants_generic_anom):
                continue

            ts_match = re.search(r"at\s+([0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}:[0-9]{2})?)", f_line)
            locator = ts_match.group(1) if ts_match else "Dataset anomaly peak"
            occ_match = re.search(r"occupancy=(\d+)", f_line)
            boost = 0.15 if (wants_sound_anom or wants_slope_anom or wants_co2_anom or wants_temp_anom) else 0.0
            items.append(
                EvidenceItem(
                    modality="sensor",
                    evidence_kind="recorded_measurement",
                    source_label="Occupancy_Estimation.csv",
                    source_locator=locator,
                    score=min(1.0, round(0.55 + boost + 0.08 * len(overlap), 3)),
                    score_type="sensor_keyword_match",
                    excerpt=f_line,
                    metadata={
                        "timestamp": locator,
                        "occupancy_at_peak": int(occ_match.group(1)) if occ_match else None,
                        "origin": "sensor_dataset",
                        "synchronized": False,
                    },
                )
            )

    return items


def retrieve_cross_modal_evidence(
    question: str,
    modalities: list[str],
    top_k_per_modality: int = 3,
) -> dict[str, Any]:
    """Retrieve normalized EvidenceItem records per requested modality using calibrated relevance filtering."""
    by_modality: dict[str, list[dict[str, Any]]] = {}
    evidence_items: list[dict[str, Any]] = []
    unavailable_notes: list[str] = []
    diagnostics: dict[str, Any] = {}
    sources: dict[str, Any] = {}

    if "audio" in modalities:
        try:
            audio_hits = audio_service.search_audio_transcripts(question, top_k=top_k_per_modality)
            if audio_hits:
                sources["audio"] = audio_hits
                aud_items = [
                    EvidenceItem(
                        modality="audio",
                        evidence_kind="transcript_excerpt",
                        source_label=h["recording_id"],
                        source_locator=f"[{h['time']}]",
                        score=float(h["score"]),
                        score_type=str(h.get("score_type", "dense_minilm_cosine")),
                        excerpt=h["text"][:320],
                        metadata={"recording_id": h["recording_id"], "time": h["time"]},
                    ).to_dict()
                    for h in audio_hits
                ]
                by_modality["audio"] = aud_items
                evidence_items.extend(aud_items)
                diagnostics["audio"] = {
                    "status": "matched",
                    "count": len(aud_items),
                    "score_type": aud_items[0]["score_type"],
                    "top_score": aud_items[0]["score"],
                }
            else:
                sources["audio"] = []
                by_modality["audio"] = []
                diagnostics["audio"] = {"status": "below_threshold", "count": 0}
                unavailable_notes.append("Audio transcripts had no sufficiently relevant match above threshold.")
        except Exception as exc:
            sources["audio"] = []
            by_modality["audio"] = []
            diagnostics["audio"] = {"status": "unavailable", "error": str(exc)}
            unavailable_notes.append(f"Audio unavailable ({exc}).")

    if "video" in modalities:
        try:
            stored_yolo_count = len(video_service.get_video_analyses())
            vid_hits = video_service.retrieve_lecture_chunks(question, k=top_k_per_modality)
            yolo_hits = video_service.search_yolo_analyses(question, top_k=top_k_per_modality)
            vid_items: list[dict[str, Any]] = []
            vid_sources: list[dict[str, Any]] = []

            for h in vid_hits:
                vid_sources.append(
                    {
                        "title": h["lecture"],
                        "time_range": h["time_range"],
                        "score": h["score"],
                        "score_type": h.get("score_type", "dense_minilm_cosine"),
                        "kind": "lecture_transcript",
                        "kind_category": "Transcript Excerpt",
                        "text": h["text"][:240],
                    }
                )
                vid_items.append(
                    EvidenceItem(
                        modality="video",
                        evidence_kind="lecture_transcript",
                        source_label=h["lecture"],
                        source_locator=f"[{h['time_range']}]",
                        score=float(h["score"]),
                        score_type=str(h.get("score_type", "dense_minilm_cosine")),
                        excerpt=h["text"][:320],
                        metadata={"lecture": h["lecture"], "time_range": h["time_range"]},
                    ).to_dict()
                )

            for y in yolo_hits:
                vid_sources.append(
                    {
                        "title": f"YOLO: {y['source']}",
                        "time_range": y["frame_range"],
                        "score": y["score"],
                        "score_type": y["score_type"],
                        "kind": "yolo_detection",
                        "kind_category": "Model Prediction",
                        "analysis_id": y["analysis_id"],
                        "class_counts": y["class_counts"],
                        "class_confidences": y.get("class_confidences", {}),
                        "origin": y.get("origin", "stored_yolo_analysis"),
                        "text": y["excerpt"][:240],
                    }
                )
                vid_items.append(
                    EvidenceItem(
                        modality="video",
                        evidence_kind="yolo_detection",
                        source_label=y["source"],
                        source_locator=f"analysis:{y['analysis_id']} [{y['frame_range']}]",
                        score=float(y["score"]),
                        score_type=str(y["score_type"]),
                        excerpt=y["excerpt"],
                        metadata={
                            "analysis_id": y["analysis_id"],
                            "created_at": y.get("created_at"),
                            "origin": y.get("origin", "stored_yolo_analysis"),
                            "total_detections": y["total_detections"],
                            "class_counts": y["class_counts"],
                            "class_confidences": y.get("class_confidences", {}),
                            "detections_preview": y.get("detections_preview", []),
                            "frames_sampled": y["frames_sampled"],
                            "frame_refs": y.get("frame_refs", []),
                            "severe_blur_frames": y["severe_blur_frames"],
                            "frames_enhanced": y.get("frames_enhanced", 0),
                        },
                    ).to_dict()
                )

            sources["video"] = vid_sources
            by_modality["video"] = vid_items
            q_det_ask = bool(
                set(re.findall(r"[a-z0-9_]+", question.lower()))
                & {"yolo", "detect", "detected", "detection", "detections", "bounding", "skateboard", "sports_ball"}
            )
            if vid_items:
                evidence_items.extend(vid_items)
                diagnostics["video"] = {
                    "status": "matched",
                    "count": len(vid_items),
                    "lecture_hits": len(vid_hits),
                    "yolo_hits": len(yolo_hits),
                    "stored_yolo_count": stored_yolo_count,
                }
                if q_det_ask and not yolo_hits and stored_yolo_count == 0:
                    unavailable_notes.append(
                        "No stored YOLOv11 image/video analyses exist in runtime state (video_analyses.json is empty); only MIT lecture transcript segments matched."
                    )
            else:
                status_v = "unavailable" if (stored_yolo_count == 0 and q_det_ask) else "below_threshold"
                diagnostics["video"] = {
                    "status": status_v,
                    "count": 0,
                    "lecture_hits": 0,
                    "yolo_hits": 0,
                    "stored_yolo_count": stored_yolo_count,
                }
                if stored_yolo_count == 0:
                    unavailable_notes.append(
                        "No stored YOLOv11 image/video analyses exist in runtime state (video_analyses.json is empty), and MIT lecture video segments returned no relevant matches above threshold."
                    )
                else:
                    unavailable_notes.append("Video lecture index and stored YOLO analyses returned no relevant matches above threshold.")
        except Exception as exc:
            sources["video"] = []
            by_modality["video"] = []
            diagnostics["video"] = {"status": "unavailable", "error": str(exc)}
            unavailable_notes.append(f"Video unavailable ({exc}).")

    if "text" in modalities:
        try:
            text_hits = text_service.search_chunks(
                question,
                top_k=max(3, top_k_per_modality),
                min_score=text_service.TEXT_DENSE_MIN_SCORE,
            )
            if text_hits:
                sources["text"] = [
                    {
                        "document_name": c["document_name"],
                        "page_number": c["page_number"],
                        "section": c["section"],
                        "score": c["score"],
                        "extraction_source": c.get("extraction_source", "native_pdf"),
                        "ocr_confidence": c.get("ocr_confidence"),
                        "kind_category": "Document Guidance",
                    }
                    for c in text_hits
                ]
                txt_items = [
                    EvidenceItem(
                        modality="text",
                        evidence_kind=(
                            "ocr_document_chunk"
                            if c.get("extraction_source") == "rapidocr_printed"
                            else "document_chunk"
                        ),
                        source_label=c["document_name"],
                        source_locator=f"p. {c['page_number']} · {c['section']}",
                        score=float(c["score"]),
                        score_type=str(c.get("score_type", "dense_bge_cosine")),
                        excerpt=c["text"][:360],
                        metadata={
                            "document_type": c.get("document_type", "document"),
                            "page_number": c["page_number"],
                            "section": c["section"],
                            "chunk_id": c.get("chunk_id", ""),
                            "extraction_source": c.get("extraction_source", "native_pdf"),
                            "ocr_confidence": c.get("ocr_confidence"),
                        },
                    ).to_dict()
                    for c in text_hits
                ]
                by_modality["text"] = txt_items
                evidence_items.extend(txt_items)
                diagnostics["text"] = {
                    "status": "matched",
                    "count": len(txt_items),
                    "score_type": "dense_bge_cosine",
                    "top_score": txt_items[0]["score"],
                }
            else:
                sources["text"] = []
                by_modality["text"] = []
                diagnostics["text"] = {"status": "below_threshold", "count": 0}
                unavailable_notes.append(
                    f"Text documents did not meet the calibrated similarity threshold ({text_service.TEXT_DENSE_MIN_SCORE}) for this question."
                )
        except Exception as exc:
            sources["text"] = []
            by_modality["text"] = []
            diagnostics["text"] = {"status": "unavailable", "error": str(exc)}
            unavailable_notes.append(f"Text unavailable ({exc}).")

    if "sensor" in modalities:
        try:
            sensor_ev = sensor_service.get_cross_modal_evidence()
            if not sensor_ev.get("available"):
                sources["sensor"] = {"summary_findings": []}
                by_modality["sensor"] = []
                diagnostics["sensor"] = {"status": "unavailable", "error": sensor_ev.get("error", "missing model")}
                unavailable_notes.append(
                    f"Sensor data unavailable ({sensor_ev.get('error', 'missing model')})."
                )
            else:
                sen_items = [it.to_dict() for it in _select_sensor_evidence_items(question, sensor_ev)]
                by_modality["sensor"] = sen_items
                if sen_items:
                    sources["sensor"] = {"summary_findings": [it["excerpt"] for it in sen_items]}
                    evidence_items.extend(sen_items)
                    diagnostics["sensor"] = {"status": "matched", "count": len(sen_items)}
                else:
                    sources["sensor"] = {"summary_findings": []}
                    diagnostics["sensor"] = {"status": "not_relevant", "count": 0}
                    unavailable_notes.append("Sensor/IoT metrics did not match the query focus.")
        except Exception as exc:
            sources["sensor"] = {"summary_findings": []}
            by_modality["sensor"] = []
            diagnostics["sensor"] = {"status": "unavailable", "error": str(exc)}
            unavailable_notes.append(f"Sensor unavailable ({exc}).")

    return {
        "question": question,
        "modalities_requested": list(modalities),
        "evidence_items": evidence_items,
        "by_modality": by_modality,
        "sources": sources,
        "unavailable_notes": unavailable_notes,
        "retrieval_diagnostics": diagnostics,
    }


def _analyze_cross_modal_evidence(
    question: str,
    ret: dict[str, Any],
) -> dict[str, Any]:
    """Stage A — Deterministic evidence grouping, citation claims, scope & contradiction/gap checks."""
    by_mod = ret["by_modality"]
    requested = ret["modalities_requested"]
    matched_mods = [m for m in ("audio", "video", "text", "sensor") if by_mod.get(m)]

    evidence_claims: list[dict[str, Any]] = []
    supporting_sources: list[dict[str, Any]] = []

    for mod in matched_mods:
        for it in by_mod[mod]:
            cat = _kind_category(it["evidence_kind"])
            supporting_sources.append(
                {
                    "modality": mod,
                    "evidence_kind": it["evidence_kind"],
                    "kind_category": cat,
                    "source_label": it["source_label"],
                    "source_locator": it["source_locator"],
                    "score": it["score"],
                    "score_type": it["score_type"],
                    "ocr_confidence": (it.get("metadata") or {}).get("ocr_confidence"),
                }
            )
            evidence_claims.append(
                {
                    "claim": it["excerpt"],
                    "modality": mod,
                    "evidence_kind": it["evidence_kind"],
                    "kind_category": cat,
                    "source_label": it["source_label"],
                    "source_locator": it["source_locator"],
                    "score": it["score"],
                    "score_type": it["score_type"],
                }
            )

    conflicts_or_gaps: list[dict[str, Any]] = []
    vid_items = by_mod.get("video") or []
    txt_items = by_mod.get("text") or []
    aud_items = by_mod.get("audio") or []
    sen_items = by_mod.get("sensor") or []

    # 1) Complementary / Supporting Relationships
    vid_lectures = [v for v in vid_items if v["evidence_kind"] == "lecture_transcript"]
    vid_yolos = [v for v in vid_items if v["evidence_kind"] == "yolo_detection"]
    txt_mit = [t for t in txt_items if "6.0001" in t["source_label"] or "lecture" in t["source_label"].lower()]
    if vid_lectures and txt_mit:
        conflicts_or_gaps.append(
            {
                "type": "supporting",
                "severity": "info",
                "modalities": ["video", "text"],
                "summary": (
                    f"Lecture alignment: Video segment {vid_lectures[0]['source_label']} {vid_lectures[0]['source_locator']} "
                    f"complements {txt_mit[0]['source_label']} ({txt_mit[0]['source_locator']})."
                ),
            }
        )

    txt_osha = [t for t in txt_items if "osha" in t["source_label"].lower() or t.get("metadata", {}).get("document_type") == "lab_safety"]
    if sen_items and txt_osha:
        conflicts_or_gaps.append(
            {
                "type": "supporting",
                "severity": "info",
                "modalities": ["sensor", "text"],
                "summary": (
                    f"Safety vs. Sensor context: Sensor findings ({sen_items[0]['source_locator']}) "
                    f"can be evaluated alongside {txt_osha[0]['source_label']} ({txt_osha[0]['source_locator']}), "
                    "noting that UCI Sensor readings are historical environmental logs rather than campus laboratory sensors."
                ),
            }
        )

    txt_cdc = [t for t in txt_items if "cdc" in t["source_label"].lower() or "concussion" in t["excerpt"].lower()]
    if vid_yolos and txt_cdc:
        conflicts_or_gaps.append(
            {
                "type": "supporting",
                "severity": "info",
                "modalities": ["video", "text"],
                "summary": (
                    f"Sports activity context: YOLOv11 detection {vid_yolos[0]['source_label']} ({vid_yolos[0]['source_locator']}) "
                    f"pairs with safety guidance in {txt_cdc[0]['source_label']} ({txt_cdc[0]['source_locator']})."
                ),
            }
        )

    if vid_yolos and txt_osha:
        conflicts_or_gaps.append(
            {
                "type": "supporting",
                "severity": "info",
                "modalities": ["video", "text"],
                "summary": (
                    f"Visual inspection vs. laboratory guidance: YOLOv11 prediction on {vid_yolos[0]['source_label']} "
                    f"({vid_yolos[0]['source_locator']}) provides frame-level model predictions alongside {txt_osha[0]['source_label']} "
                    f"({txt_osha[0]['source_locator']}); sources are unsynchronized."
                ),
            }
        )

    if aud_items and (txt_items or vid_items):
        partner_mod = "video" if vid_items and not txt_items else ("text" if txt_items else "video")
        partner_item = (vid_items if partner_mod == "video" else txt_items)[0]
        conflicts_or_gaps.append(
            {
                "type": "complementary",
                "severity": "info",
                "modalities": ["audio", partner_mod],
                "summary": (
                    f"Audio excerpt {aud_items[0]['source_label']} {aud_items[0]['source_locator']} "
                    f"provides spoken context alongside {partner_item['source_label']} ({partner_item['source_locator']}); "
                    "spoken and partner timestamps originate from separate recordings."
                ),
            }
        )

    # 2) Potential Contradiction Checks (cautious, respecting unsynchronized scopes)
    if vid_yolos and sen_items:
        yolo_top = vid_yolos[0]
        yolo_meta = yolo_top.get("metadata") or {}
        yolo_persons = int((yolo_meta.get("class_counts") or {}).get("person", 0))
        stat_item = next((s for s in sen_items if s["evidence_kind"] == "dataset_statistic"), None)
        meas_item = next((s for s in sen_items if s["evidence_kind"] == "recorded_measurement"), None)
        occ_rate = float((stat_item.get("metadata") or {}).get("occupied_rate_pct") or 0.0) if stat_item else None
        occ_at_peak = (meas_item.get("metadata") or {}).get("occupancy_at_peak") if meas_item else None

        if yolo_persons == 0 and ((occ_rate is not None and occ_rate > 0.0) or occ_at_peak == 1):
            conflicts_or_gaps.append(
                {
                    "type": "potential_conflict",
                    "severity": "warning",
                    "modalities": ["video", "sensor"],
                    "summary": (
                        f"Potential visual vs. sensor occupancy discrepancy: YOLOv11 on {yolo_top['source_label']} "
                        f"({yolo_top['source_locator']}) detected 0 'person' instances, whereas Sensor logs report occupancy "
                        f"({stat_item['source_locator'] if stat_item else meas_item['source_locator']}). "
                        "Sources are unsynchronized across separate locations/times, so this does not prove a same-room sensor error."
                    ),
                }
            )
        elif yolo_persons > 0 and occ_at_peak == 0:
            conflicts_or_gaps.append(
                {
                    "type": "potential_conflict",
                    "severity": "warning",
                    "modalities": ["video", "sensor"],
                    "summary": (
                        f"Potential visual vs. sensor discrepancy: YOLOv11 detected {yolo_persons} person(s) in {yolo_top['source_label']} "
                        f"({yolo_top['source_locator']}), whereas peak Sensor measurement {meas_item['source_locator']} logged occupancy=0. "
                        "Observation times and rooms are separate and unsynchronized."
                    ),
                }
            )

    # Low-confidence OCR reliability check
    for t in txt_items:
        conf = (t.get("metadata") or {}).get("ocr_confidence")
        if t["evidence_kind"] == "ocr_document_chunk" and isinstance(conf, (int, float)) and conf < 0.75:
            conflicts_or_gaps.append(
                {
                    "type": "evidence_gap",
                    "severity": "warning",
                    "modalities": ["text"],
                    "summary": (
                        f"Low OCR confidence ({conf:.2f}) on {t['source_label']} ({t['source_locator']}); "
                        "verify scanned wording before relying on this excerpt."
                    ),
                }
            )

    # 3) Observation Scope & Timestamp Mismatch Disclosure
    if len(matched_mods) >= 2:
        scope_parts = []
        for mod in matched_mods:
            top = by_mod[mod][0]
            scope_parts.append(f"{mod.capitalize()}: {top['source_label']} [{top['source_locator']}]")
        conflicts_or_gaps.append(
            {
                "type": "scope_difference",
                "severity": "info",
                "modalities": matched_mods,
                "summary": (
                    "Separate observation scopes & timestamps (not synchronized): "
                    + "; ".join(scope_parts)
                    + ". Physical room identity across media/sensor datasets is unknown."
                ),
            }
        )

    # 4) Missing / Insufficient Comparison Checks
    if len(requested) >= 2 and len(matched_mods) == 1:
        conflicts_or_gaps.append(
            {
                "type": "insufficient_comparison",
                "severity": "warning",
                "modalities": requested,
                "summary": (
                    f"Only 1 of {len(requested)} requested modalities ({matched_mods[0]}) returned evidence above threshold; "
                    "cross-source comparison is incomplete."
                ),
            }
        )
    elif not matched_mods:
        conflicts_or_gaps.append(
            {
                "type": "missing_evidence",
                "severity": "warning",
                "modalities": requested,
                "summary": "None of the requested modalities returned sufficiently relevant evidence for this query.",
            }
        )

    if ret["unavailable_notes"]:
        for note in ret["unavailable_notes"]:
            conflicts_or_gaps.append(
                {
                    "type": "missing_evidence",
                    "severity": "info",
                    "modalities": requested,
                    "summary": note,
                }
            )

    return {
        "matched_modalities": matched_mods,
        "evidence_claims": evidence_claims,
        "supporting_sources": supporting_sources,
        "conflicts_or_gaps": conflicts_or_gaps,
    }


def _count_tokens(text: str, tokenizer: Any | None) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, int(len(text.split()) * 1.35))


_BOILERPLATE_SENTENCE_PATTERNS = (
    "mit opencourseware",
    "ocw.mit.edu",
    "creative commons license",
    "make a donation",
    "view additional materials",
    "download slides and .py",
    "this guidance document is not a standard",
    "guidance occupational safety and health administration u.s.",
    "occupational safety and health administration u.s.",
    "creating no new legal obligations",
    "for working men and women; by authorizing enforcement",
    "in their efforts to assure safe and healthful",
)

_FRAGMENT_LEAD_WORDS = frozenset({
    "also", "although", "and", "because", "but", "for", "however", "if",
    "in addition", "meanwhile", "moreover", "or", "since", "so", "therefore",
    "though", "unless", "until", "when", "where", "while",
})

_TRAILING_DANGLING_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "because", "but", "by",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "how",
    "if", "in", "into", "is", "it", "not", "of", "on", "or", "should",
    "since", "so", "than", "that", "the", "their", "then", "these", "they",
    "this", "to", "until", "was", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "would",
})


def _strip_slide_and_asr_noise(excerpt: str) -> str:
    """Clean markdown/OCR headers, MIT OCW slide clutter, and spoken filler artifacts."""
    cleaned = re.sub(r"\[[^\]]+\]", " ", excerpt)
    cleaned = re.sub(r"\s*≥\s*", " at least ", cleaned)
    cleaned = re.sub(r"\s*≤\s*", " at most ", cleaned)
    cleaned = re.sub(r"\(download slides[^)]*\)", " ", cleaned, flags=re.I)
    cleaned = re.sub(
        r"(?:The following content is provided under a Creative Commons license\.?|"
        r"Your support will help MIT OpenCourseWare[^.]*\.|"
        r"To make a donation or view additional materials[^.]*?ocw\.mit\.edu\.?)",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\b\d+\.\d+\s+LECTURE\s+\d+\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"[|#*]+|\s+>\s+", " ", cleaned)
    # Remove isolated ALL-CAPS slide banner tokens/phrases like "BRANCHING, ITERATION" or "LAST TIME - ... TODAY -"
    cleaned = re.sub(r"\b(?:LAST TIME|TODAY|WELCOME!|COURSE INFO|CONTROL FLOW:?)\b\s*[-:,]*", " ", cleaned)
    cleaned = re.sub(r"\s+-\s+", ", ", cleaned)
    # Collapse broken ASR mid-sentence period before lowercase continuation (e.g. "does not. is actually")
    cleaned = re.sub(r"\.\s+([a-z])", r", \1", cleaned)
    cleaned = " ".join(cleaned.split()).lstrip(" ,;:-")
    # Drop unbalanced leading/trailing quotes if an OCR/PDF chunk truncated mid-quotation
    if cleaned.count('"') % 2 == 1:
        cleaned = cleaned.replace('"', "")
    # Remove leading conversational fillers common in lecture/interview transcripts
    cleaned = re.sub(
        r"^(?:(?:So|Yeah|Okay|Well|Right|Now|Um|Uh|Actually|And|But),?\s+)+",
        "",
        cleaned,
        flags=re.I,
    ).strip(" ,;:-")
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _split_clean_sentences(cleaned: str) -> list[str]:
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    good: list[str] = []
    for s in raw_sents:
        low = s.lower()
        if any(bp in low for bp in _BOILERPLATE_SENTENCE_PATTERNS):
            continue
        words = s.split()
        if len(words) < 4:
            continue
        alpha_words = [w for w in words if any(c.isalpha() for c in w)]
        # Skip pure uppercase slide banners (e.g., "BRANCHING, ITERATION, STRINGS.")
        if alpha_words and sum(1 for w in alpha_words if w.isupper() and len(w) > 2) / len(alpha_words) >= 0.55:
            continue
        good.append(s)
    return good


def _trim_to_token_budget(text: str, max_tokens: int, tokenizer: Any | None) -> str:
    """Trim cleanly to complete sentences or clause/word boundaries without mid-word truncation."""
    if max_tokens <= 0:
        return ""
    if _count_tokens(text, tokenizer) <= max_tokens:
        return text

    # First prefer prefix of complete sentences
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    sent_acc = ""
    for s in sents:
        cand = f"{sent_acc} {s}".strip() if sent_acc else s
        if _count_tokens(cand, tokenizer) <= max_tokens:
            sent_acc = cand
        else:
            break
    if sent_acc and len(sent_acc.split()) >= 8:
        return sent_acc

    # Otherwise binary-search on words and close cleanly at punctuation (no "..." or half-words)
    words = text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid]).strip()
        if _count_tokens(cand, tokenizer) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    if not best:
        return ""
    # Trim back trailing dangling stop words so partial clauses don't end on "and" / "of" / "the"
    best_words = best.rstrip(".,;:!?- ").split()
    while len(best_words) > 6 and best_words[-1].lower().strip(".,;:!?") in _TRAILING_DANGLING_WORDS:
        best_words.pop()
    trimmed = " ".join(best_words).rstrip(",;:- ")
    if trimmed and trimmed[-1] not in ".!?":
        trimmed += "."
    return trimmed


def _clean_prose_for_seq2seq(question: str, excerpt: str) -> str:
    """Strip headers/boilerplate and pick top query-relevant clean sentence(s)."""
    cleaned = _strip_slide_and_asr_noise(excerpt)
    sents = _split_clean_sentences(cleaned)
    if not sents:
        return cleaned
    q_toks = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3}
    if not q_toks:
        return " ".join(sents[:2])
    ranked = sorted(
        sents,
        key=lambda s: len(q_toks & set(re.findall(r"[a-z0-9]+", s.lower()))),
        reverse=True,
    )
    return " ".join(ranked[:2])


def _build_token_budgeted_prompt(
    question: str,
    by_modality: dict[str, list[dict[str, Any]]],
    tokenizer: Any | None,
    is_seq2seq: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Allocate prompt token budget evenly across ALL matched modalities using template-free prose."""
    matched_mods = [m for m in ("audio", "video", "text", "sensor") if by_modality.get(m)]
    header = "Context:\n"
    footer = (
        f"\n\nQuestion: {question}\n"
        "Answer in clear, complete sentences using only facts from the context:"
    )

    if not is_seq2seq:
        max_input = 3072
        evidence_budget = 2200
    else:
        max_input = MAX_SEQ2SEQ_ENCODER_TOKENS
        overhead = _count_tokens(header + footer, tokenizer) + 16
        evidence_budget = max(180, max_input - overhead)

    per_mod_budget = max(48, evidence_budget // max(1, len(matched_mods)))
    plain_labels = {
        "audio": "Audio",
        "video": "Video",
        "text": "Document",
        "sensor": "Sensor",
    }
    mod_blocks: list[str] = []
    per_mod_tokens: dict[str, int] = {}

    for mod in matched_mods:
        items = by_modality[mod]
        snippets: list[str] = []
        used = 0
        for it in items[:2]:
            prose = _clean_prose_for_seq2seq(question, it["excerpt"])
            if not prose:
                continue
            # Keep natural prose without "- Note (...):" bullets that FLAN-T5-small mimics verbatim
            line = f"{plain_labels[mod]} ({it['source_label']}): {prose}"
            rem = per_mod_budget - used
            if rem <= 16:
                break
            trimmed = _trim_to_token_budget(line, rem, tokenizer)
            if trimmed:
                snippets.append(trimmed)
                used += _count_tokens(trimmed + "\n", tokenizer)
        block = "\n".join(snippets)
        per_mod_tokens[mod] = _count_tokens(block, tokenizer)
        mod_blocks.append(block)

    full_prompt = header + "\n".join(mod_blocks) + footer
    total_tokens = _count_tokens(full_prompt, tokenizer)
    report = {
        "max_encoder_tokens": max_input,
        "prompt_tokens": total_tokens,
        "within_budget": total_tokens <= max_input,
        "active_modalities": matched_mods,
        "per_modality_tokens": per_mod_tokens,
        "per_modality_budget": per_mod_budget,
    }
    return full_prompt, report


def _strip_prompt_echoes(text: str) -> str:
    cleaned = text.strip()
    prefix_re = re.compile(
        r"^(?:Campus Evidence Notes:|Context:|Notes:|Evidence:|Summary:|Answer:|"
        r"-?\s*(?:Audio(?:\s+recording)?|Video|Document|Sensor|Text)\s*(?:notes?)?\s*(?:\([^)]+\))?:)\s*",
        flags=re.I,
    )
    # Loop in case FLAN-T5 stacks multiple prefixes like "Notes: - Document note (...):"
    for _ in range(4):
        nxt = prefix_re.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    cleaned = re.sub(r"\.\.\.+$", ".", cleaned)
    return cleaned


def _detect_generation_defect(
    raw_text: str,
    cleaned_text: str,
    by_modality: dict[str, list[dict[str, Any]]] | None = None,
    question: str = "",
) -> str | None:
    """Return a defect reason if FLAN-T5 output is poor/broken prose and should use deterministic fallback."""
    low = cleaned_text.strip().lower()
    raw_low = raw_text.strip().lower()
    if not low or len(low.split()) < 7 or len(low) < 40 or low.startswith("["):
        return "empty_or_short"

    if question:
        q_low = " ".join(question.lower().rstrip("?.! ").split())
        low_trim = " ".join(low.rstrip("?.! ").split())
        q_words = set(re.findall(r"[a-z0-9]+", q_low))
        o_words = re.findall(r"[a-z0-9]+", low_trim)
        if low_trim and (low_trim in q_low or (len(o_words) <= 14 and o_words and sum(1 for w in o_words if w in q_words) / len(o_words) >= 0.78)):
            return "prompt_echo"

    boilerplate_phrases = (
        "synthesize the key facts",
        "do not invent unobserved",
        "summarize what the notes show",
        "cite source labels/pages",
        "campus evidence notes",
        "answer in clear, complete sentences",
        "using only facts from the context",
        " - sensor note",
        " - video note",
        " - document note",
        " - audio recording note",
        " - audio (",
        " - video (",
        " - document (",
        " - sensor (",
        "document note (",
        "sensor note (",
        "video note (",
        "audio recording note (",
    )
    if any(p in low for p in boilerplate_phrases) or any(p in raw_low for p in boilerplate_phrases[5:]):
        return "prompt_echo"

    if re.search(r"(?:^|\s)(?:audio|video|document|sensor)\s*\([^)]{2,80}\)\s*(?::|\.)?", raw_low):
        return "prompt_echo"

    if "..." in cleaned_text or cleaned_text.count('"') % 2 == 1 or cleaned_text.count("(") != cleaned_text.count(")"):
        return "fragmented_or_incomplete"

    # Lowercase restart immediately after sentence punctuation (e.g. "does not. is actually")
    if re.search(r"[.!?]\s+[a-z]", cleaned_text):
        return "fragmented_or_incomplete"

    # Detect dangling short final clause like "... work shift. In addition, when workers."
    tail_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_text.strip()) if s.strip()]
    if len(tail_sents) >= 2:
        last_sent = tail_sents[-1].lower().rstrip(".!?")
        if len(last_sent.split()) <= 5 and any(last_sent.startswith(pfx) for pfx in _FRAGMENT_LEAD_WORDS):
            return "fragmented_or_incomplete"

    # Dangling final word indicating cut-off generation
    words = cleaned_text.split()
    last_tok = words[-1].lower().strip(".,;:!?\"'")
    if last_tok in _TRAILING_DANGLING_WORDS:
        return "fragmented_or_incomplete"

    # Raw ALL-CAPS slide heading dump
    alpha_words = [w for w in words if any(c.isalpha() for c in w)]
    if len(alpha_words) >= 4:
        caps_ratio = sum(1 for w in alpha_words if w.isupper() and len(w) > 2) / len(alpha_words)
        if caps_ratio >= 0.40:
            return "uppercase_slide_noise"

    # Repeated 3-gram phrase or excessive word repetition
    norm_words = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words]
    norm_words = [w for w in norm_words if w]
    if len(norm_words) >= 9:
        trigrams = [tuple(norm_words[i : i + 3]) for i in range(len(norm_words) - 2)]
        counts: dict[tuple[str, ...], int] = {}
        for tg in trigrams:
            counts[tg] = counts.get(tg, 0) + 1
            if counts[tg] >= 2:
                return "repeated_phrase"
        if len(set(norm_words)) / len(norm_words) < 0.50:
            return "repeated_phrase"

    # For multi-modal queries (>=2 matched modalities), fall back if FLAN-T5 only echoed a single modality
    if by_modality:
        matched_mods = [m for m in ("audio", "video", "text", "sensor") if by_modality.get(m)]
        if len(matched_mods) >= 2:
            # Check how many modalities' distinctive evidence tokens or source names appear in cleaned_text
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            out_toks = set(re.findall(r"[a-z0-9]+", cleaned_text.lower()))
            covered_mods = 0
            for m in matched_mods:
                mod_items = by_modality[m][:2]
                src_toks: set[str] = set()
                ex_toks: set[str] = set()
                for it in mod_items:
                    src_toks.update(
                        t for t in re.findall(r"[a-z0-9]+", it["source_label"].lower())
                        if len(t) >= 3 and t not in ENGLISH_STOP_WORDS and t not in {"lecture", "audio", "video", "sensor", "document", "csv", "pdf"}
                    )
                    ex_toks.update(
                        t for t in re.findall(r"[a-z0-9]+", it["excerpt"].lower())
                        if len(t) >= 4 and t not in ENGLISH_STOP_WORDS
                    )
                if (out_toks & src_toks) or len(out_toks & ex_toks) >= 2:
                    covered_mods += 1
            if covered_mods < 2:
                return "single_modality_echo"

    return None


def _is_degenerate_generation(text: str) -> bool:
    return _detect_generation_defect(text, text) is not None


def _format_readable_excerpt(question: str, excerpt: str, max_words: int = 44) -> str:
    """Select clean query-relevant sentence(s) and end on clean punctuation without mid-word breaks."""
    prose = _clean_prose_for_seq2seq(question, excerpt)
    if not prose:
        return excerpt.strip()
    sents = _split_clean_sentences(prose)
    if sents:
        acc: list[str] = []
        w_cnt = 0
        for s in sents:
            sw = s.split()
            if acc and w_cnt + len(sw) > max_words:
                break
            acc.append(s)
            w_cnt += len(sw)
            if w_cnt >= 16:
                break
        cand = " ".join(acc) if acc else sents[0]
        words = cand.split()
        # Keep the complete first sentence up to 52 words only when it actually ends cleanly on punctuation
        if cand.endswith((".", "!", "?")) and (len(words) <= 52 or (len(acc) > 1 and len(words) <= max_words + 6)):
            return cand
        prose = cand
    words = prose.split()
    # If upstream excerpt (e.g., 320/360 char slice) didn't end cleanly on punctuation, drop potential clipped final token
    if len(words) > 6 and excerpt.rstrip() and excerpt.rstrip()[-1] not in ".!?)":
        words = words[:-1]
    if len(words) <= max_words:
        sub = list(words)
    else:
        sub = words[:max_words]
    while len(sub) > 8 and sub[-1].lower().strip(".,;:!?") in _TRAILING_DANGLING_WORDS:
        sub.pop()
    out = " ".join(sub).rstrip(",;:- ")
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _compose_deterministic_synthesis(
    by_modality: dict[str, list[dict[str, Any]]],
    analysis: dict[str, Any],
    question: str = "",
) -> str:
    matched_mods = analysis["matched_modalities"]
    clauses: list[str] = []
    verb_map = {
        "Observed Data": "records",
        "Model Prediction": "reports",
        "Document Guidance": "states",
        "Transcript Excerpt": "notes",
    }
    for mod in matched_mods:
        top = by_modality[mod][0]
        cat_label = _kind_category(top["evidence_kind"])
        verb = verb_map.get(cat_label, "reports")
        snippet = _format_readable_excerpt(question, top["excerpt"])
        clauses.append(
            f"{mod.capitalize()} ({cat_label.lower()}, {top['source_label']} {top['source_locator']}) {verb}: {snippet}"
        )
    rel_note = next(
        (
            c["summary"]
            for c in analysis["conflicts_or_gaps"]
            if c["type"] in ("potential_conflict", "supporting", "complementary", "insufficient_comparison")
        ),
        "",
    )
    if rel_note:
        clauses.append(rel_note)
    return " ".join(clauses)


def _generate_grounded_synthesis(
    question: str,
    ret: dict[str, Any],
    analysis: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Stage B — Reuse loaded FLAN-T5-small on template-free budgeted evidence with readability & grounding fallback."""
    matched_mods = analysis["matched_modalities"]
    if not matched_mods:
        return (
            "Insufficient grounded evidence was retrieved across the selected modalities to answer this question.",
            {
                "max_encoder_tokens": MAX_SEQ2SEQ_ENCODER_TOKENS,
                "prompt_tokens": 0,
                "within_budget": True,
                "active_modalities": [],
                "per_modality_tokens": {},
                "llm_skipped": True,
                "synthesis_fallback": False,
                "fallback_reason": None,
            },
        )

    comps = text_service._get_components()
    llm = comps["rag"].llm
    prompt, budget_report = _build_token_budgeted_prompt(
        question=question,
        by_modality=ret["by_modality"],
        tokenizer=getattr(llm, "tokenizer", None),
        is_seq2seq=bool(getattr(llm, "is_seq2seq", True)),
    )

    try:
        sys_prompt = (
            ""
            if getattr(llm, "is_seq2seq", True)
            else (
                "Synthesize a concise, strictly grounded answer using ONLY the provided multi-modal notes. "
                "Distinguish observed data, model predictions, and document guidance; cite source labels."
            )
        )
        raw_gen = llm.generate(
            system_prompt=sys_prompt,
            user_prompt=prompt,
            max_new_tokens=96,
            min_new_tokens=12,
        ).strip()
    except Exception:
        raw_gen = ""

    cleaned = _strip_prompt_echoes(raw_gen)
    defect = _detect_generation_defect(raw_gen, cleaned, by_modality=ret["by_modality"], question=question)
    if defect is not None:
        final_syn = _compose_deterministic_synthesis(ret["by_modality"], analysis, question=question)
        budget_report["synthesis_fallback"] = True
        budget_report["fallback_reason"] = defect
    else:
        final_syn = f"{cleaned.rstrip('.')}." if not cleaned.endswith((".", "!", "?")) else cleaned
        rel_note = next(
            (
                c["summary"]
                for c in analysis["conflicts_or_gaps"]
                if c["type"] in ("potential_conflict", "supporting", "complementary", "insufficient_comparison")
            ),
            "",
        )
        if rel_note and (len(matched_mods) >= 2 or len(ret["modalities_requested"]) >= 2):
            if rel_note.split()[0].lower() not in final_syn.lower():
                final_syn = f"{final_syn} {rel_note}"
        budget_report["synthesis_fallback"] = False
        budget_report["fallback_reason"] = None

    budget_report["llm_skipped"] = False
    budget_report["model_id"] = getattr(llm, "model_id", "google/flan-t5-small")
    return final_syn, budget_report


def ask_cross_modal(question: str, modalities: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ret = retrieve_cross_modal_evidence(question=question, modalities=modalities)
    analysis = _analyze_cross_modal_evidence(question=question, ret=ret)
    synthesis, token_report = _generate_grounded_synthesis(question=question, ret=ret, analysis=analysis)

    matched_mods = analysis["matched_modalities"]
    conflicts_or_gaps = analysis["conflicts_or_gaps"]
    coverage_notes = ret["unavailable_notes"]

    # Build readable narrative preserving full source traceability
    parts: list[str] = [synthesis]
    if matched_mods:
        bullet_lines: list[str] = []
        for mod in matched_mods:
            for it in ret["by_modality"][mod]:
                cat = _kind_category(it["evidence_kind"])
                bullet_lines.append(
                    f"- [{mod.upper()} · {cat} | {it['source_label']} ({it['source_locator']}) | {it['score_type']}={it['score']}]: "
                    f"{it['excerpt'][:220]}"
                )
        parts.append("**Grounded Supporting Evidence:**\n" + "\n".join(bullet_lines))

    rel_lines = [
        f"- [{c['type'].upper()}] {c['summary']}"
        for c in conflicts_or_gaps
        if c["type"] != "missing_evidence"
    ]
    if rel_lines:
        parts.append("**Cross-Source Relationships, Conflicts & Scope Notes:**\n" + "\n".join(rel_lines))

    if coverage_notes:
        parts.append("**Coverage / Availability Notes:**\n" + "\n".join(f"- {n}" for n in coverage_notes))

    full_content = "\n\n".join(parts)
    elapsed = round(time.perf_counter() - t0, 3)
    now = datetime.now(timezone.utc).isoformat()

    diagnostics = {
        **ret["retrieval_diagnostics"],
        "token_budget": token_report,
    }

    user_msg = {
        "id": f"usr_{uuid4().hex[:8]}",
        "role": "user",
        "content": question,
        "modalities": modalities,
        "timestamp": now,
    }
    assistant_msg = {
        "id": f"ast_{uuid4().hex[:8]}",
        "role": "assistant",
        "content": full_content,
        "answer": full_content,
        "synthesis": synthesis,
        "modalities": modalities,
        "sources": ret["sources"],
        "evidence_claims": analysis["evidence_claims"],
        "supporting_sources": analysis["supporting_sources"],
        "conflicts_or_gaps": conflicts_or_gaps,
        "coverage_notes": coverage_notes,
        "modality_availability": ret["retrieval_diagnostics"],
        "evidence_items": ret["evidence_items"],
        "retrieval_diagnostics": diagnostics,
        "latency_sec": elapsed,
        "timestamp": now,
    }
    append_cross_modal_messages([user_msg, assistant_msg])
    log_activity(
        "cross_modal",
        "ask",
        f"Synthesized {len(ret['evidence_items'])} items across [{', '.join(modalities)}] in {elapsed}s",
    )
    return assistant_msg

"""Cross-Modal Intelligence service (Milestones 5.1–5.4: retrieval, sufficiency, claim grounding, reasoning, and synthesis)."""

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


_CONTENT_STOP_WORDS = frozenset({
    "about", "across", "after", "against", "all", "also", "alongside", "and",
    "any", "are", "because", "before", "between", "both", "but", "can",
    "compare", "compared", "conditions", "connect", "could", "data", "dataset",
    "datasets", "describe", "did", "different", "does", "during", "each",
    "evidence", "excerpt", "explain", "findings", "for", "from", "guidance",
    "had", "has", "have", "historical", "how", "identify", "into", "its",
    "level", "levels", "like", "logs", "match", "matched", "measurement",
    "measurements", "metric", "metrics", "modalities", "modality", "model",
    "more", "most", "not", "notes", "observed", "only", "other", "our", "out",
    "outline", "outlines", "overall", "practice", "practices", "prediction",
    "predictions", "provided", "provides", "question", "readings", "records",
    "regarding", "report", "reports", "retrieved", "safety", "same",
    "separate", "should", "show", "shows", "some", "source", "sources",
    "state", "states", "statistics", "such", "summarize", "summary", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "three", "through", "timestamps", "transcript", "under",
    "unsynchronized", "use", "using", "versus", "very", "was", "what", "when",
    "where", "whereas", "which", "while", "who", "why", "will", "with",
    "within", "without", "would", "you",
})


def _token_matches_evidence(tok: str, ev_toks: set[str]) -> bool:
    if tok in ev_toks:
        return True
    if len(tok) >= 5:
        stem = tok[:5]
        if any(et.startswith(stem) or tok.startswith(et[:5]) for et in ev_toks if len(et) >= 4):
            return True
    # Common inflected verb/noun tail -> 4-char stem check for short tokens like peak/peaking/peaks
    if len(tok) >= 6:
        stem4 = tok[:4]
        return any(et == stem4 or (len(et) >= 4 and et.startswith(stem4) and abs(len(et) - len(tok)) <= 3) for et in ev_toks)
    return False


def _extract_content_tokens(text: str, min_len: int = 4) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= min_len and tok not in _CONTENT_STOP_WORDS
    }


def _extract_verifiable_numbers(text: str) -> set[str]:
    """Extract measurements, percentages, years, timestamps, thresholds, and non-trivial numerals."""
    out: set[str] = set()
    # Strip trailing ".0" cleanly so "1270.0" and "1270" match while preserving significant decimals like "98.3" or "0.35"
    for raw in re.findall(r"\b\d+(?:\.\d+)?%?", text):
        is_pct = raw.endswith("%")
        num_s = raw[:-1] if is_pct else raw
        try:
            val = float(num_s)
        except ValueError:
            continue
        # Ignore tiny structural indices like "1", "2", "3", "4" unless explicit decimal or percentage
        if "." not in num_s and not is_pct and val <= 5:
            continue
        norm = f"{int(val)}" if val.is_integer() else f"{val:g}"
        out.add(f"{norm}%" if is_pct else norm)
    return out


def _is_reference_bibliography_item(item: dict[str, Any]) -> bool:
    loc = str(item.get("source_locator") or "").lower()
    ex = str(item.get("excerpt") or "").strip().lower()
    return ("references" in loc) or ex.startswith("references ")


def _assess_item_support_strength(question: str, item: dict[str, Any]) -> Literal["direct", "indirect", "weak"]:
    """Classify per-item support strength without mixing raw modality scores."""
    q_toks = _extract_content_tokens(question, min_len=3)
    item_text = f"{item.get('source_label', '')} {item.get('excerpt', '')}"
    it_toks = _extract_content_tokens(item_text, min_len=3)
    overlap = q_toks & it_toks
    mod = item.get("modality", "")
    kind = item.get("evidence_kind", "")
    score = float(item.get("score") or 0.0)
    score_type = str(item.get("score_type") or "")
    meta = item.get("metadata") or {}

    if kind == "ocr_document_chunk":
        ocr_c = meta.get("ocr_confidence")
        if isinstance(ocr_c, (int, float)) and ocr_c < 0.75:
            return "weak"

    if kind == "yolo_detection":
        frames_sampled = int(meta.get("frames_sampled") or 0)
        severe_blur = int(meta.get("severe_blur_frames") or 0)
        total_dets = int(meta.get("total_detections") or 0)
        if frames_sampled > 0 and severe_blur >= frames_sampled and total_dets == 0:
            return "weak"
        if score >= 0.38 or (len(overlap) >= 1 and total_dets >= 0 and score >= 0.25):
            return "direct"
        return "indirect" if score >= 0.20 else "weak"

    # Reference/bibliography sections alone do not directly answer procedural/safety/content questions
    if _is_reference_bibliography_item(item) and not (q_toks & {"reference", "references", "citation", "burnett"}):
        return "indirect" if len(overlap) >= 1 else "weak"

    if mod == "text":
        if score >= 0.72 or (score >= 0.67 and len(overlap) >= 2):
            return "direct"
        if score >= 0.65 and (len(overlap) >= 1 or score >= 0.69):
            return "indirect"
        return "weak"

    if mod == "audio":
        if "tfidf" in score_type:
            return "direct" if score >= 0.34 else ("indirect" if len(overlap) >= 1 else "weak")
        if score >= 0.46 or (score >= 0.40 and len(overlap) >= 2):
            return "direct"
        if score >= 0.40 and len(overlap) >= 1:
            return "indirect"
        return "weak"

    if mod == "video":
        if "tfidf" in score_type:
            return "direct" if score >= 0.26 else ("indirect" if len(overlap) >= 1 else "weak")
        if score >= 0.43 or (score >= 0.38 and len(overlap) >= 2):
            return "direct"
        if score >= 0.37 and (len(overlap) >= 1 or score >= 0.40):
            return "indirect"
        return "weak"

    if mod == "sensor":
        if score >= 0.60 or (kind == "model_prediction" and len(overlap) >= 2):
            return "direct"
        if score >= 0.45:
            return "indirect"
        return "weak"

    return "weak"


def _assess_evidence_sufficiency(
    question: str,
    ret: dict[str, Any],
    conflicts_or_gaps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Determine overall direct/partial/insufficient verdict preserving modality-specific scores."""
    requested = ret["modalities_requested"]
    by_mod = ret["by_modality"]
    matched_mods = [m for m in ("audio", "video", "text", "sensor") if by_mod.get(m)]
    q_toks = _extract_content_tokens(question, min_len=3)

    direct_count = 0
    indirect_count = 0
    weak_count = 0
    per_mod: dict[str, dict[str, Any]] = {}
    rank_val = {"direct": 3, "indirect": 2, "weak": 1}

    all_matched_toks: set[str] = set()
    for mod in requested:
        items = by_mod.get(mod) or []
        if not items:
            diag = (ret.get("retrieval_diagnostics") or {}).get(mod) or {}
            per_mod[mod] = {
                "status": diag.get("status", "missing"),
                "best_strength": "none",
                "count": 0,
            }
            continue
        strengths = [str(it.get("support_strength") or "weak") for it in items]
        best = max(strengths, key=lambda s: rank_val.get(s, 0))
        for it in items:
            st = str(it.get("support_strength") or "weak")
            if st == "direct":
                direct_count += 1
            elif st == "indirect":
                indirect_count += 1
            else:
                weak_count += 1
            all_matched_toks.update(_extract_content_tokens(f"{it['source_label']} {it['excerpt']}", min_len=3))
        per_mod[mod] = {
            "status": "matched",
            "best_strength": best,
            "count": len(items),
            "top_score": items[0]["score"],
            "score_type": items[0]["score_type"],
        }

    total_overlap = len(q_toks & all_matched_toks)
    has_conflict = any(c.get("type") == "potential_conflict" for c in conflicts_or_gaps)
    has_low_ocr = any(c.get("type") == "evidence_gap" for c in conflicts_or_gaps)

    if not matched_mods:
        status: Literal["sufficient", "partial", "insufficient"] = "insufficient"
        reason = "No requested modality returned evidence meeting calibrated retrieval thresholds."
    elif direct_count == 0 and indirect_count == 0:
        status = "insufficient"
        reason = "Only weak evidence matches with insufficient topical or reliability support were retrieved; avoiding a confident conclusion."
    elif direct_count == 0 and total_overlap < 2 and len(q_toks) >= 3:
        status = "insufficient"
        reason = "Retrieved passages lack direct concept overlap with the core question; evidence is insufficient for a supported conclusion."
    elif len(matched_mods) < len(requested):
        missing = [m for m in requested if m not in matched_mods]
        status = "partial"
        reason = (
            f"Partial evidence coverage: {len(matched_mods)} of {len(requested)} requested modalities matched "
            f"(missing/unavailable: {', '.join(missing)})."
        )
    elif direct_count == 0:
        status = "partial"
        reason = "Retrieved evidence provides only indirect or peripheral support without direct factual confirmation."
    elif has_conflict or has_low_ocr:
        status = "partial"
        reason = (
            "All requested modalities returned evidence, with reliability caveats or potential cross-source discrepancies requiring review."
        )
    else:
        direct_mods = sum(1 for m in matched_mods if per_mod[m]["best_strength"] == "direct")
        if direct_mods >= len(matched_mods):
            status = "sufficient"
            reason = (
                f"Direct evidence retrieved across {'all requested modalities' if len(requested) > 1 else matched_mods[0]} "
                "using modality-specific thresholds and explicit source locators."
            )
        else:
            status = "partial"
            reason = "At least one modality returned only indirect support alongside direct sources."

    return {
        "status": status,
        "reason": reason,
        "direct_count": direct_count,
        "indirect_count": indirect_count,
        "weak_count": weak_count,
        "per_modality": per_mod,
    }


def _analyze_cross_modal_evidence(
    question: str,
    ret: dict[str, Any],
) -> dict[str, Any]:
    """Stage A — Deterministic evidence grouping, sufficiency scoring, relationship & scope/conflict checks."""
    by_mod = ret["by_modality"]
    requested = ret["modalities_requested"]
    matched_mods = [m for m in ("audio", "video", "text", "sensor") if by_mod.get(m)]

    supporting_sources: list[dict[str, Any]] = []
    for mod in matched_mods:
        for it in by_mod[mod]:
            strength = _assess_item_support_strength(question, it)
            it["support_strength"] = strength
            cat = _kind_category(it["evidence_kind"])
            supporting_sources.append(
                {
                    "modality": mod,
                    "evidence_kind": it["evidence_kind"],
                    "kind_category": cat,
                    "support_strength": strength,
                    "source_label": it["source_label"],
                    "source_locator": it["source_locator"],
                    "score": it["score"],
                    "score_type": it["score_type"],
                    "ocr_confidence": (it.get("metadata") or {}).get("ocr_confidence"),
                }
            )

    conflicts_or_gaps: list[dict[str, Any]] = []
    vid_items = by_mod.get("video") or []
    txt_items = by_mod.get("text") or []
    aud_items = by_mod.get("audio") or []
    sen_items = by_mod.get("sensor") or []

    # Helper to measure topical alignment between two evidence lists without conflating separate topics
    def _pair_topical_overlap(items_a: list[dict[str, Any]], items_b: list[dict[str, Any]]) -> set[str]:
        toks_a: set[str] = set()
        toks_b: set[str] = set()
        for x in items_a[:2]:
            toks_a.update(_extract_content_tokens(f"{x['source_label']} {x['excerpt']}", min_len=4))
        for y in items_b[:2]:
            toks_b.update(_extract_content_tokens(f"{y['source_label']} {y['excerpt']}", min_len=4))
        return toks_a & toks_b

    # 1) Complementary / Supporting vs Distinct-Topic Relationships
    vid_lectures = [v for v in vid_items if v["evidence_kind"] == "lecture_transcript"]
    vid_yolos = [v for v in vid_items if v["evidence_kind"] == "yolo_detection"]
    txt_mit = [t for t in txt_items if "6.0001" in t["source_label"] or "lecture" in t["source_label"].lower()]
    if vid_lectures and txt_mit:
        shared_terms = sorted(_pair_topical_overlap(vid_lectures, txt_mit))[:5]
        term_note = f" Shared concepts: {', '.join(shared_terms)}." if shared_terms else ""
        conflicts_or_gaps.append(
            {
                "type": "supporting",
                "severity": "info",
                "modalities": ["video", "text"],
                "summary": (
                    f"Lecture alignment: Video segment {vid_lectures[0]['source_label']} {vid_lectures[0]['source_locator']} "
                    f"supports {txt_mit[0]['source_label']} ({txt_mit[0]['source_locator']}).{term_note}"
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
                    f"pairs with safety guidance in {txt_cdc[0]['source_label']} ({txt_cdc[0]['source_locator']}) across separate unsynchronized sources."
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
        partner_list = vid_items if partner_mod == "video" else txt_items
        partner_item = partner_list[0]
        shared_terms = sorted(_pair_topical_overlap(aud_items, partner_list))[:5]
        if shared_terms:
            conflicts_or_gaps.append(
                {
                    "type": "complementary",
                    "severity": "info",
                    "modalities": ["audio", partner_mod],
                    "summary": (
                        f"Topically aligned complementary evidence (shared: {', '.join(shared_terms)}): "
                        f"Audio excerpt {aud_items[0]['source_label']} {aud_items[0]['source_locator']} "
                        f"complements {partner_item['source_label']} ({partner_item['source_locator']}); "
                        "spoken and partner timestamps originate from separate recordings."
                    ),
                }
            )
        else:
            conflicts_or_gaps.append(
                {
                    "type": "distinct_topics",
                    "severity": "info",
                    "modalities": ["audio", partner_mod],
                    "summary": (
                        f"Distinct topics across separate sources (not mutually corroborating): "
                        f"Audio excerpt {aud_items[0]['source_label']} {aud_items[0]['source_locator']} and "
                        f"{partner_mod.capitalize()} {partner_item['source_label']} ({partner_item['source_locator']}) address unrelated subjects."
                    ),
                }
            )

    # Disclose clearly when Sensor dataset belongs to an independent historical domain vs. spoken/lecture media
    if sen_items and (aud_items or vid_lectures) and not txt_osha and not vid_yolos:
        conflicts_or_gaps.append(
            {
                "type": "distinct_topics",
                "severity": "info",
                "modalities": ["sensor"] + ([ "audio"] if aud_items else []) + (["video"] if vid_lectures else []),
                "summary": (
                    f"Independent telemetry domain: UCI Sensor logs ({sen_items[0]['source_locator']}) record office environmental "
                    "measurements and are unrelated in time/location to audio or lecture recordings."
                ),
            }
        )

    # Sensor observation nuance: ambient sound peak with occupancy=0 & RF prediction distinction
    sound_peak = next(
        (s for s in sen_items if s["evidence_kind"] == "recorded_measurement" and "sound" in s["excerpt"].lower()),
        None,
    )
    if sound_peak and (sound_peak.get("metadata") or {}).get("occupancy_at_peak") == 0:
        conflicts_or_gaps.append(
            {
                "type": "observation_note",
                "severity": "info",
                "modalities": ["sensor"],
                "summary": (
                    f"Sensor observation note: Peak ambient sound at {sound_peak['source_locator']} occurred while "
                    "logged room occupancy was 0; cause is unverified from telemetry alone."
                ),
            }
        )

    # 2) Potential Contradiction Checks (only when comparable attributes exist, always respecting unsynchronized scopes)
    if vid_yolos and sen_items:
        yolo_top = vid_yolos[0]
        yolo_meta = yolo_top.get("metadata") or {}
        yolo_persons = int((yolo_meta.get("class_counts") or {}).get("person", 0))
        stat_item = next((s for s in sen_items if s["evidence_kind"] == "dataset_statistic"), None)
        meas_item = next((s for s in sen_items if s["evidence_kind"] == "recorded_measurement"), None)
        occ_rate = float((stat_item.get("metadata") or {}).get("occupied_rate_pct") or 0.0) if stat_item else None
        occ_at_peak = (meas_item.get("metadata") or {}).get("occupancy_at_peak") if meas_item else None

        if yolo_persons == 0 and ((occ_rate is not None and occ_rate > 0.0) or occ_at_peak in (1, 2, 3)):
            conflicts_or_gaps.append(
                {
                    "type": "potential_conflict",
                    "severity": "warning",
                    "modalities": ["video", "sensor"],
                    "summary": (
                        f"Potential visual vs. sensor occupancy discrepancy: YOLOv11 on {yolo_top['source_label']} "
                        f"({yolo_top['source_locator']}) detected 0 'person' instances, whereas Sensor logs report occupancy "
                        f"({stat_item['source_locator'] if stat_item else meas_item['source_locator']}). "
                        "Observation timestamps and locations are unsynchronized, so this is not a confirmed same-room contradiction."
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

    # 3) Observation Scope & Timestamp Mismatch Disclosure (covering all distinct source locators across matched items)
    if len(matched_mods) >= 2:
        scope_parts: list[str] = []
        seen_scope: set[tuple[str, str]] = set()
        for mod in matched_mods:
            for item in by_mod[mod]:
                pair = (item["source_label"], item["source_locator"])
                if pair in seen_scope:
                    continue
                seen_scope.add(pair)
                cat = _kind_category(item["evidence_kind"])
                created = (item.get("metadata") or {}).get("created_at")
                ts_extra = f", recorded {created[:19]}" if isinstance(created, str) and created else ""
                scope_parts.append(
                    f"{mod.capitalize()} ({cat}): {item['source_label']} [{item['source_locator']}{ts_extra}]"
                )
                if len(scope_parts) >= 6:
                    break
            if len(scope_parts) >= 6:
                break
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
    elif len(requested) == 1 and len(matched_mods) == 1:
        only_mod = matched_mods[0]
        top_it = by_mod[only_mod][0]
        conflicts_or_gaps.append(
            {
                "type": "single_modality_scope",
                "severity": "info",
                "modalities": [only_mod],
                "summary": (
                    f"Single-modality scope ({only_mod.capitalize()} · {_kind_category(top_it['evidence_kind'])}): "
                    f"derived from {top_it['source_label']} [{top_it['source_locator']}] "
                    f"(support: {top_it.get('support_strength', 'indirect')}); cross-source corroboration was not requested."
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

    sufficiency = _assess_evidence_sufficiency(question, ret, conflicts_or_gaps)
    if sufficiency["status"] == "insufficient" and matched_mods:
        conflicts_or_gaps.append(
            {
                "type": "missing_evidence",
                "severity": "warning",
                "modalities": matched_mods,
                "summary": sufficiency["reason"],
            }
        )

    return {
        "matched_modalities": matched_mods,
        "supporting_sources": supporting_sources,
        "conflicts_or_gaps": conflicts_or_gaps,
        "evidence_sufficiency": sufficiency,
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


_SYNTH_SPLIT_RE = re.compile(
    r"(?<!\bp)(?<!\bpp)(?<!\bno)(?<!\bvs)(?<!\bdr)(?<!\bmr)(?<!\bu\.s)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+"
)


def _split_synthesis_claims(synthesis: str) -> list[str]:
    """Split synthesis narrative into sentence-level claims while preserving abbreviations & locators."""
    parts = [s.strip() for s in _SYNTH_SPLIT_RE.split(synthesis.strip()) if s.strip()]
    claims: list[str] = []
    for p in parts:
        # Merge ultra-short orphaned continuation fragments cleanly
        if claims and len(p.split()) <= 3:
            claims[-1] = f"{claims[-1]} {p}"
        else:
            claims.append(p)
    return claims


def _item_searchable_corpus(item: dict[str, Any]) -> str:
    meta = item.get("metadata") or {}
    meta_vals: list[str] = []
    for k in ("source_label", "timestamp", "date_range", "created_at", "total_detections", "frames_sampled", "occupied_rate_pct", "co2_max", "temp_max"):
        if meta.get(k) is not None:
            meta_vals.append(str(meta[k]))
    for lbl, cc in (meta.get("class_confidences") or {}).items():
        meta_vals.append(str(lbl))
        if isinstance(cc, dict):
            if "count" in cc:
                meta_vals.append(str(cc["count"]))
            if "max_conf" in cc:
                meta_vals.append(f"{cc['max_conf'] * 100:.0f}%")
            if "mean_conf" in cc:
                meta_vals.append(f"{cc['mean_conf'] * 100:.0f}%")
    return " ".join([
        str(item.get("modality") or ""),
        str(_kind_category(str(item.get("evidence_kind") or ""))),
        str(item.get("source_label") or ""),
        str(item.get("source_locator") or ""),
        str(item.get("excerpt") or ""),
        " ".join(meta_vals),
    ])


def _verify_answer_claims(
    synthesis: str,
    evidence_items: list[dict[str, Any]],
    conflicts_or_gaps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stage 2 — Decompose final synthesis into claims, bind exact EvidenceItems, and flag unsupported claims."""
    raw_claims = _split_synthesis_claims(synthesis)
    ev_corpora = [_item_searchable_corpus(it) for it in evidence_items]
    ev_tokens_list = [_extract_content_tokens(c, min_len=3) for c in ev_corpora]
    ev_nums_list = [_extract_verifiable_numbers(c) for c in ev_corpora]

    rel_summaries = [
        (c, _extract_content_tokens(c.get("summary", ""), min_len=4), _extract_verifiable_numbers(c.get("summary", "")))
        for c in conflicts_or_gaps
    ]

    verified_claims: list[dict[str, Any]] = []
    factual_count = 0
    supported_count = 0
    partial_count = 0
    unsupported_count = 0
    citation_links_valid = True

    valid_locators = {(it["source_label"], it["source_locator"]) for it in evidence_items}

    for c_text in raw_claims:
        c_low = c_text.strip().lower()
        c_toks = _extract_content_tokens(c_text, min_len=4)
        c_nums = _extract_verifiable_numbers(c_text)

        # 1) Explicit sufficiency/caveat disclosures must never fabricate citations or count as unsupported facts
        _suf_prefixes = (
            "insufficient grounded evidence",
            "cross-source comparison is incomplete",
            "all requested modalities returned evidence",
            "partial evidence coverage:",
            "retrieved evidence provides only indirect",
            "at least one modality returned only indirect",
            "direct evidence retrieved across",
            "only weak evidence matches",
            "no requested modality returned",
        )
        if any(c_low.startswith(pfx) for pfx in _suf_prefixes):
            verified_claims.append(
                {
                    "claim": c_text,
                    "claim_kind": "sufficiency_disclosure",
                    "support_status": (
                        "insufficient_evidence"
                        if c_low.startswith(("insufficient grounded evidence", "only weak evidence matches", "no requested modality returned"))
                        else "partially_supported"
                    ),
                    "citations": [],
                    "ungrounded_numbers": [],
                }
            )
            continue

        # 2) Check Stage A deterministic cross-source / relationship / scope notes
        matched_rel = None
        best_rel_cov = 0.0
        for cg, r_toks, r_nums in rel_summaries:
            if not r_toks:
                continue
            ov = len(c_toks & r_toks) / max(1, len(c_toks))
            if (c_text.strip() in cg.get("summary", "") or ov >= 0.72) and c_nums.issubset(r_nums):
                if ov > best_rel_cov:
                    best_rel_cov = ov
                    matched_rel = cg

        if matched_rel is not None:
            rel_mods = set(matched_rel.get("modalities") or [])
            linked = [
                it for it in evidence_items
                if (it["modality"] in rel_mods) and (
                    it["source_label"].lower() in c_low
                    or it["source_locator"].lower() in c_low
                    or not rel_mods
                )
            ]
            if not linked:
                linked = [it for it in evidence_items if it["modality"] in rel_mods][:2]
            cits = [
                {
                    "modality": it["modality"],
                    "evidence_kind": it["evidence_kind"],
                    "kind_category": _kind_category(it["evidence_kind"]),
                    "support_strength": it.get("support_strength", "indirect"),
                    "source_label": it["source_label"],
                    "source_locator": it["source_locator"],
                    "score": it["score"],
                    "score_type": it["score_type"],
                }
                for it in linked[:3]
            ]
            if not all((ci["source_label"], ci["source_locator"]) in valid_locators for ci in cits):
                citation_links_valid = False
            status_rel = (
                "partially_supported"
                if matched_rel.get("type") in ("potential_conflict", "insufficient_comparison", "evidence_gap", "distinct_topics")
                else "supported"
            )
            if not cits and matched_rel.get("type") in ("missing_evidence", "insufficient_comparison"):
                status_rel = "insufficient_evidence"
            verified_claims.append(
                {
                    "claim": c_text,
                    "claim_kind": "relationship",
                    "relationship_type": matched_rel.get("type"),
                    "support_status": status_rel,
                    "citations": cits,
                    "ungrounded_numbers": [],
                }
            )
            continue

        # 3) Factual synthesis claim verification against retrieved EvidenceItems
        factual_count += 1
        if not evidence_items:
            unsupported_count += 1
            verified_claims.append(
                {
                    "claim": c_text,
                    "claim_kind": "factual",
                    "support_status": "unsupported",
                    "citations": [],
                    "ungrounded_numbers": sorted(c_nums),
                }
            )
            continue

        # Score each EvidenceItem against this claim (matching exact tokens and simple morphological roots)
        scored_evs: list[tuple[float, int]] = []
        matched_toks_by_idx: dict[int, set[str]] = {}
        for idx, it in enumerate(evidence_items):
            m_toks = {t for t in c_toks if _token_matches_evidence(t, ev_tokens_list[idx])}
            matched_toks_by_idx[idx] = m_toks
            tok_ov = len(m_toks)
            num_ov = len(c_nums & ev_nums_list[idx])
            src_hit = 2.0 if it["source_label"].lower() in c_low else 0.0
            loc_hit = 1.5 if it["source_locator"].lower() in c_low else 0.0
            rel_score = tok_ov + 1.5 * num_ov + src_hit + loc_hit
            if tok_ov >= 1 or num_ov >= 1 or src_hit > 0:
                scored_evs.append((rel_score, idx))
        scored_evs.sort(reverse=True)

        # Link top matching EvidenceItems (preferring items that contribute unique tokens/numbers)
        chosen_indices: list[int] = []
        covered_toks: set[str] = set()
        covered_nums: set[str] = set()
        for _, idx in scored_evs:
            new_cov = matched_toks_by_idx[idx] - covered_toks
            new_num = (c_nums & ev_nums_list[idx]) - covered_nums
            if not chosen_indices or new_cov or new_num:
                chosen_indices.append(idx)
                covered_toks.update(matched_toks_by_idx[idx])
                covered_nums.update(c_nums & ev_nums_list[idx])
            if len(chosen_indices) >= 3:
                break

        missing_nums = sorted(c_nums - covered_nums)
        tok_coverage = (len(covered_toks) / len(c_toks)) if c_toks else 0.0

        if missing_nums or not chosen_indices or (c_toks and tok_coverage < 0.45):
            claim_status: Literal["supported", "partially_supported", "unsupported"] = "unsupported"
            unsupported_count += 1
        else:
            strengths = [str(evidence_items[i].get("support_strength") or "indirect") for i in chosen_indices]
            if tok_coverage >= 0.70 and "direct" in strengths and len(chosen_indices) >= 1:
                claim_status = "supported"
                supported_count += 1
            else:
                claim_status = "partially_supported"
                partial_count += 1

        cits = [
            {
                "modality": evidence_items[i]["modality"],
                "evidence_kind": evidence_items[i]["evidence_kind"],
                "kind_category": _kind_category(evidence_items[i]["evidence_kind"]),
                "support_strength": evidence_items[i].get("support_strength", "indirect"),
                "source_label": evidence_items[i]["source_label"],
                "source_locator": evidence_items[i]["source_locator"],
                "score": evidence_items[i]["score"],
                "score_type": evidence_items[i]["score_type"],
            }
            for i in chosen_indices
        ] if claim_status != "unsupported" else []

        if not all((ci["source_label"], ci["source_locator"]) in valid_locators for ci in cits):
            citation_links_valid = False

        verified_claims.append(
            {
                "claim": c_text,
                "claim_kind": "factual",
                "support_status": claim_status,
                "citations": cits,
                "ungrounded_numbers": missing_nums,
            }
        )

    total_claims = len(verified_claims)
    cited_claims = [c for c in verified_claims if c["citations"]]
    all_cits_valid = citation_links_valid and all(
        (ci["source_label"], ci["source_locator"]) in valid_locators
        for c in cited_claims
        for ci in c["citations"]
    )

    return {
        "claims": verified_claims,
        "metrics": {
            "total_claims": total_claims,
            "factual_claims": factual_count,
            "supported_claims": supported_count,
            "partially_supported_claims": partial_count,
            "unsupported_claims": unsupported_count,
            "unsupported_claim_rate": round(unsupported_count / max(1, factual_count), 4) if factual_count else 0.0,
            "claim_citation_accuracy": 1.0 if all_cits_valid else 0.0,
        },
    }


def _compose_deterministic_synthesis(
    by_modality: dict[str, list[dict[str, Any]]],
    analysis: dict[str, Any],
    question: str = "",
) -> str:
    sufficiency = analysis.get("evidence_sufficiency") or {}
    if sufficiency.get("status") == "insufficient":
        return f"Insufficient grounded evidence to provide a supported conclusion: {sufficiency.get('reason', 'No sufficiently relevant evidence matched.')}"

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
            if c["type"] in ("potential_conflict", "supporting", "complementary", "distinct_topics", "insufficient_comparison")
        ),
        "",
    )
    if rel_note:
        clauses.append(rel_note)
    if sufficiency.get("status") == "partial" and "incomplete" not in rel_note.lower():
        clauses.append(str(sufficiency.get("reason") or ""))
    return " ".join(c for c in clauses if c)


def _generate_grounded_synthesis(
    question: str,
    ret: dict[str, Any],
    analysis: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Stage B — Reuse FLAN-T5-small on budgeted evidence with sufficiency gating and post-synthesis claim verification."""
    matched_mods = analysis["matched_modalities"]
    sufficiency = analysis["evidence_sufficiency"]
    conflicts_or_gaps = analysis["conflicts_or_gaps"]
    evidence_items = ret["evidence_items"]

    # Refuse confident synthesis cleanly when evidence is missing OR weak-only/ungrounded
    if not matched_mods or sufficiency["status"] == "insufficient":
        msg = (
            "Insufficient grounded evidence was retrieved across the selected modalities to answer this question."
            if not matched_mods
            else f"Insufficient grounded evidence to provide a supported conclusion: {sufficiency['reason']}"
        )
        verification = _verify_answer_claims(msg, evidence_items, conflicts_or_gaps)
        return (
            msg,
            {
                "max_encoder_tokens": MAX_SEQ2SEQ_ENCODER_TOKENS,
                "prompt_tokens": 0,
                "within_budget": True,
                "active_modalities": matched_mods,
                "per_modality_tokens": {},
                "llm_skipped": True,
                "synthesis_fallback": False,
                "fallback_reason": "insufficient_evidence" if matched_mods else None,
            },
            verification,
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
    rejected_llm_claims: list[dict[str, Any]] = []

    # Always check factual claim grounding before falling back for multi-modality coverage so fabricated claims get caught & logged
    if cleaned and defect in (None, "single_modality_echo"):
        pre_ver = _verify_answer_claims(cleaned, evidence_items, conflicts_or_gaps)
        pre_bad = [c for c in pre_ver["claims"] if c["support_status"] == "unsupported"]
        if pre_bad or pre_ver["metrics"]["claim_citation_accuracy"] < 1.0:
            rejected_llm_claims = pre_bad
            defect = "unsupported_claim_guard"

    if defect is not None:
        final_syn = _compose_deterministic_synthesis(ret["by_modality"], analysis, question=question)
        budget_report["synthesis_fallback"] = True
        budget_report["fallback_reason"] = defect
    else:
        candidate_syn = f"{cleaned.rstrip('.')}." if not cleaned.endswith((".", "!", "?")) else cleaned
        rel_note = next(
            (
                c["summary"]
                for c in conflicts_or_gaps
                if c["type"] in ("potential_conflict", "supporting", "complementary", "distinct_topics", "insufficient_comparison")
            ),
            "",
        )
        if rel_note and (len(matched_mods) >= 2 or len(ret["modalities_requested"]) >= 2):
            if rel_note.split()[0].lower() not in candidate_syn.lower():
                candidate_syn = f"{candidate_syn} {rel_note}"

        candidate_ver = _verify_answer_claims(candidate_syn, evidence_items, conflicts_or_gaps)
        bad_claims = [c for c in candidate_ver["claims"] if c["support_status"] == "unsupported"]
        if bad_claims or candidate_ver["metrics"]["claim_citation_accuracy"] < 1.0:
            rejected_llm_claims = bad_claims
            final_syn = _compose_deterministic_synthesis(ret["by_modality"], analysis, question=question)
            budget_report["synthesis_fallback"] = True
            budget_report["fallback_reason"] = "unsupported_claim_guard"
        else:
            final_syn = candidate_syn
            budget_report["synthesis_fallback"] = False
            budget_report["fallback_reason"] = None

    final_ver = _verify_answer_claims(final_syn, evidence_items, conflicts_or_gaps)
    budget_report["llm_skipped"] = False
    budget_report["model_id"] = getattr(llm, "model_id", "google/flan-t5-small")
    if rejected_llm_claims:
        budget_report["rejected_generated_claims"] = [c["claim"] for c in rejected_llm_claims]
    return final_syn, budget_report, final_ver


def ask_cross_modal(question: str, modalities: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ret = retrieve_cross_modal_evidence(question=question, modalities=modalities)
    analysis = _analyze_cross_modal_evidence(question=question, ret=ret)
    synthesis, token_report, claim_ver = _generate_grounded_synthesis(
        question=question, ret=ret, analysis=analysis
    )

    matched_mods = analysis["matched_modalities"]
    conflicts_or_gaps = analysis["conflicts_or_gaps"]
    coverage_notes = ret["unavailable_notes"]
    sufficiency = analysis["evidence_sufficiency"]

    # Build readable narrative preserving full source traceability
    parts: list[str] = [synthesis]
    if matched_mods:
        bullet_lines: list[str] = []
        for mod in matched_mods:
            for it in ret["by_modality"][mod]:
                cat = _kind_category(it["evidence_kind"])
                strength = it.get("support_strength", "indirect")
                bullet_lines.append(
                    f"- [{mod.upper()} · {cat} · {strength} | {it['source_label']} ({it['source_locator']}) | {it['score_type']}={it['score']}]: "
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

    grounding_metrics = {
        **claim_ver["metrics"],
        "rejected_llm_claims": token_report.get("rejected_generated_claims", []),
    }
    diagnostics = {
        **ret["retrieval_diagnostics"],
        "token_budget": token_report,
        "grounding": grounding_metrics,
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
        "evidence_sufficiency": sufficiency,
        "evidence_claims": claim_ver["claims"],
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
        f"Synthesized {len(ret['evidence_items'])} items (sufficiency={sufficiency['status']}) across [{', '.join(modalities)}] in {elapsed}s",
    )
    return assistant_msg

"""Cross-Modal Intelligence service fusing Audio, Video, Text, and Sensor evidence."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.core.state import append_cross_modal_messages, log_activity
from app.services import audio_service, sensor_service, text_service, video_service


def ask_cross_modal(question: str, modalities: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    sources: dict[str, Any] = {}
    evidence_sections: list[str] = []
    unavailable_notes: list[str] = []

    if "audio" in modalities:
        try:
            audio_hits = audio_service.search_audio_transcripts(question, top_k=3)
            if audio_hits:
                sources["audio"] = audio_hits
                lines = [
                    f"- [{h['recording_id']} {h['time']}]: {h['text'][:240]}"
                    for h in audio_hits
                ]
                evidence_sections.append("**Audio Transcripts:**\n" + "\n".join(lines))
            else:
                sources["audio"] = []
                unavailable_notes.append("Audio transcripts had no strong keyword match.")
        except Exception as exc:
            unavailable_notes.append(f"Audio unavailable ({exc}).")

    if "video" in modalities:
        try:
            vid_hits = video_service.retrieve_lecture_chunks(question, k=3)
            if vid_hits:
                sources["video"] = [
                    {
                        "title": h["lecture"],
                        "time_range": h["time_range"],
                        "score": h["score"],
                        "text": h["text"][:240],
                    }
                    for h in vid_hits
                ]
                lines = [
                    f"- [{h['lecture']} {h['time_range']}]: {h['text'][:240]}"
                    for h in vid_hits
                ]
                evidence_sections.append("**Video Lecture Segments:**\n" + "\n".join(lines))
            else:
                sources["video"] = []
                unavailable_notes.append("Video lecture index returned no matching segments.")
        except Exception as exc:
            unavailable_notes.append(f"Video unavailable ({exc}).")

    if "text" in modalities:
        try:
            text_res = text_service.ask_documents(question, top_k=3)
            cites = text_res.get("citations", [])
            if cites:
                sources["text"] = [
                    {
                        "document_name": c["document_name"],
                        "page_number": c["page_number"],
                        "section": c["section"],
                        "score": c["similarity_score"],
                    }
                    for c in cites
                ]
                evidence_sections.append(
                    "**Text Documents (RAG):**\n" + text_res.get("answer", "")
                )
            else:
                sources["text"] = []
                unavailable_notes.append(
                    "Text documents did not meet the similarity threshold for this question."
                )
        except Exception as exc:
            unavailable_notes.append(f"Text unavailable ({exc}).")

    if "sensor" in modalities:
        sensor_ev = sensor_service.get_cross_modal_evidence()
        if sensor_ev.get("available"):
            sources["sensor"] = {"summary_findings": sensor_ev["summary_findings"]}
            lines = [f"- {f}" for f in sensor_ev["summary_findings"]]
            evidence_sections.append("**IoT Sensor Dataset Insights:**\n" + "\n".join(lines))
        else:
            unavailable_notes.append(
                f"Sensor data unavailable ({sensor_ev.get('error', 'missing model')})."
            )

    if evidence_sections:
        content = (
            f"Cross-modal grounded synthesis across {', '.join(modalities)}:\n\n"
            + "\n\n".join(evidence_sections)
        )
    else:
        content = "No modality returned sufficient grounded evidence for this query."

    if unavailable_notes:
        content += "\n\n**Coverage / Availability Notes:**\n" + "\n".join(
            f"- {n}" for n in unavailable_notes
        )

    elapsed = round(time.perf_counter() - t0, 3)
    now = datetime.now(timezone.utc).isoformat()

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
        "content": content,
        "modalities": modalities,
        "sources": sources,
        "latency_sec": elapsed,
        "timestamp": now,
    }
    append_cross_modal_messages([user_msg, assistant_msg])
    log_activity(
        "cross_modal",
        "ask",
        f"Fused [{', '.join(modalities)}] in {elapsed}s",
    )
    return assistant_msg

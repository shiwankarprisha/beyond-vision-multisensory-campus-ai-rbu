"""Thread-safe persisted state for settings, runtime activity log, and cross-modal history."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import STATE_DIR

_LOCK = threading.Lock()

SETTINGS_FILE = STATE_DIR / "settings.json"
ACTIVITY_FILE = STATE_DIR / "activity.json"
CROSS_MODAL_HISTORY_FILE = STATE_DIR / "cross_modal_history.json"
VIDEO_ANALYSES_FILE = STATE_DIR / "video_analyses.json"

DEFAULT_SETTINGS = {
    "whisper_model": "small",
    "yolo_confidence": 0.4,
    "video_frame_interval_s": 2.0,
    "text_top_k": 5,
}


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def get_settings() -> dict[str, Any]:
    with _LOCK:
        stored = _read_json(SETTINGS_FILE, {})
        merged = {**DEFAULT_SETTINGS, **stored}
        return merged


def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        current = {**DEFAULT_SETTINGS, **_read_json(SETTINGS_FILE, {})}
        for key in DEFAULT_SETTINGS:
            if key in payload and payload[key] is not None:
                current[key] = payload[key]
        _write_json(SETTINGS_FILE, current)
        return current


def log_activity(modality: str, action: str, detail: str) -> dict[str, Any]:
    with _LOCK:
        items = _read_json(ACTIVITY_FILE, [])
        entry = {
            "id": f"act_{uuid4().hex[:10]}",
            "modality": modality,
            "action": action,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        items.insert(0, entry)
        items = items[:100]
        _write_json(ACTIVITY_FILE, items)
        return entry


def get_recent_activity(limit: int = 20) -> list[dict[str, Any]]:
    with _LOCK:
        items = _read_json(ACTIVITY_FILE, [])
        return items[:limit]


def get_cross_modal_history() -> list[dict[str, Any]]:
    with _LOCK:
        return _read_json(CROSS_MODAL_HISTORY_FILE, [])


def append_cross_modal_messages(messages: list[dict[str, Any]]) -> None:
    with _LOCK:
        hist = _read_json(CROSS_MODAL_HISTORY_FILE, [])
        hist.extend(messages)
        hist = hist[-100:]
        _write_json(CROSS_MODAL_HISTORY_FILE, hist)


def clear_cross_modal_history() -> None:
    with _LOCK:
        _write_json(CROSS_MODAL_HISTORY_FILE, [])


def get_video_analyses() -> list[dict[str, Any]]:
    with _LOCK:
        return _read_json(VIDEO_ANALYSES_FILE, [])


def add_video_analysis(record: dict[str, Any]) -> None:
    with _LOCK:
        items = _read_json(VIDEO_ANALYSES_FILE, [])
        items.insert(0, record)
        items = items[:30]
        _write_json(VIDEO_ANALYSES_FILE, items)


_MINILM_LOCK = threading.Lock()
_SHARED_MINILM: dict[str, Any] = {}


def get_shared_minilm(local_files_only: bool = True):
    """Thread-safe shared SentenceTransformer all-MiniLM-L6-v2 instance across Audio and Video."""
    with _MINILM_LOCK:
        if "model" not in _SHARED_MINILM:
            from sentence_transformers import SentenceTransformer

            _SHARED_MINILM["model"] = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                local_files_only=local_files_only,
            )
        return _SHARED_MINILM["model"]

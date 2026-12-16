"""Lightweight in-memory per-IP rate limiter for expensive AI inference endpoints."""

from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import HTTPException, Request


class SlidingWindowLimiter:
    """Thread-safe sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Rate limit exceeded ({self.max_requests} requests per "
                        f"{self.window_seconds}s). Please wait before retrying."
                    ),
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


heavy_inference_limiter = SlidingWindowLimiter(max_requests=25, window_seconds=60)


def enforce_heavy_rate_limit(request: Request) -> None:
    """FastAPI dependency protecting heavy LLM/YOLO/Whisper endpoints from spam."""
    client_ip = request.client.host if request.client else "unknown"
    heavy_inference_limiter.check(client_ip)

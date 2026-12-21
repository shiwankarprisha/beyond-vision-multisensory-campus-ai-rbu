"""Main FastAPI application for Beyond Vision — Multi-Sensory Campus AI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import audio, auth, cross_modal, sensor, system, text, video
from app.core.config import (
    ALLOWED_ORIGINS,
    AUTH_COOKIE_NAME,
    VIDEO_MODULE_DIR,
    VIDEO_UPLOAD_DIR,
    YOLO_FRAMES_DIR,
)
from app.core.logging import logger
from app.services import auth_service, text_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm BGE-small + FLAN-T5 + FAISS so the first UI query responds in ~5s instead of cold-loading
    try:
        text_service._get_components()
        logger.info("Text Intelligence FAISS + models pre-warmed.")
    except Exception as exc:
        logger.warning("Text warmup skipped: %s", exc)
    yield


app = FastAPI(
    title="Beyond Vision — Multi-Sensory Campus AI API",
    version="1.0.0",
    description="Unified FastAPI backend connecting Audio, Video, Text, and IoT Sensor modules.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def protect_media_mounts(request: Request, call_next):
    """Require an authenticated bv_session cookie (or Bearer token) for /media/* while preserving byte-range seeking and preventing post-logout cache reuse."""
    if request.url.path.startswith("/media/"):
        token = request.cookies.get(AUTH_COOKIE_NAME)
        if not token:
            auth_hdr = request.headers.get("Authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                token = auth_hdr[7:].strip()
        if not auth_service.get_user_from_session(token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required to access Beyond Vision media."},
                headers={"Cache-Control": "no-store"},
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
    return await call_next(request)

# Register API routers
app.include_router(auth.router)
app.include_router(system.router)
app.include_router(audio.router)
app.include_router(video.router)
app.include_router(text.router)
app.include_router(sensor.router)
app.include_router(cross_modal.router)

# Static media mounts required by BeyondVision_Frontend/src/pages/VideoPage.tsx
app.mount(
    "/media/video_uploads",
    StaticFiles(directory=str(VIDEO_UPLOAD_DIR)),
    name="video_uploads",
)
app.mount(
    "/media/yolo_frames",
    StaticFiles(directory=str(YOLO_FRAMES_DIR)),
    name="yolo_frames",
)

_yolo_dataset_imgs = VIDEO_MODULE_DIR / "dataset" / "images"
if _yolo_dataset_imgs.exists():
    app.mount(
        "/media/yolo_dataset",
        StaticFiles(directory=str(_yolo_dataset_imgs)),
        name="yolo_dataset",
    )

_ppe_dataset_dir = VIDEO_MODULE_DIR / "ppe_dataset"
if _ppe_dataset_dir.exists():
    app.mount(
        "/media/ppe_dataset",
        StaticFiles(directory=str(_ppe_dataset_dir)),
        name="ppe_dataset",
    )

_yolo_plots_dir = VIDEO_MODULE_DIR / "runs" / "detect" / "BeyondVision"
if _yolo_plots_dir.exists():
    app.mount(
        "/media/yolo_plots",
        StaticFiles(directory=str(_yolo_plots_dir)),
        name="yolo_plots",
    )

logger.info("Beyond Vision FastAPI backend initialized.")

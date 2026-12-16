"""Audio Intelligence API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile

from app.models.schemas import AudioAskRequest, AudioProcessRequest, AudioWerRequest
from app.services import audio_service, auth_service
from app.utils.rate_limiter import enforce_heavy_rate_limit

router = APIRouter(
    prefix="/api/audio",
    tags=["audio"],
    dependencies=[Depends(auth_service.require_authenticated_user)],
)


@router.get("/overview")
def audio_overview():
    return audio_service.get_overview()


@router.get("/recordings/{stem}")
def recording_detail(stem: str):
    return audio_service.get_recording_detail(stem)


@router.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    return await audio_service.handle_upload(file)


@router.post("/process", dependencies=[Depends(enforce_heavy_rate_limit)])
def process_audio(req: AudioProcessRequest):
    return audio_service.process_recording(
        stem=req.stem,
        model_name=req.model_name,
        denoise=req.denoise,
        steps=req.steps,
        force=req.force,
    )


@router.post("/ask")
def ask_audio(req: AudioAskRequest):
    return audio_service.ask_recording(
        stem=req.stem,
        question=req.question,
        top_k=req.top_k,
    )


@router.post("/evaluate-wer")
def evaluate_wer(req: AudioWerRequest):
    return audio_service.evaluate_recording_wer(
        stem=req.stem,
        reference_text=req.reference_text,
        start=req.start,
        end=req.end,
    )


@router.get("/export/{stem}")
def export_audio_transcript(stem: str, fmt: str = Query("txt", pattern="^(txt|json)$")):
    content, media_type, filename = audio_service.export_transcript(stem, fmt=fmt)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

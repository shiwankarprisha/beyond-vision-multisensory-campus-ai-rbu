"""Video Intelligence API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

from app.models.schemas import (
    VideoAnalyzeDatasetImageRequest,
    VideoAnalyzeYoloRequest,
    VideoAskRequest,
    VideoProcessLectureRequest,
)
from app.services import auth_service, video_service
from app.utils.rate_limiter import enforce_heavy_rate_limit

router = APIRouter(
    prefix="/api/video",
    tags=["video"],
    dependencies=[Depends(auth_service.require_authenticated_user)],
)


@router.get("/overview")
def video_overview():
    return video_service.get_overview()


@router.post("/upload", dependencies=[Depends(enforce_heavy_rate_limit)])
async def upload_video(file: UploadFile = File(...)):
    return await video_service.handle_upload(file)


@router.post("/analyze-yolo", dependencies=[Depends(enforce_heavy_rate_limit)])
def analyze_yolo(req: VideoAnalyzeYoloRequest):
    return video_service.analyze_yolo_media(
        filename=req.filename,
        model_type=req.model_type,
        conf=req.conf,
        interval_s=req.interval_s,
        max_frames=req.max_frames,
        enhance_mode=req.enhance_mode,
        clahe=req.clahe,
        sharpen_strength=req.sharpen_strength,
        deblur_mild=req.deblur_mild,
        blur_threshold=req.blur_threshold,
        include_osha_guidance=req.include_osha_guidance,
    )


@router.post("/analyze-dataset-image", dependencies=[Depends(enforce_heavy_rate_limit)])
def analyze_dataset_image(req: VideoAnalyzeDatasetImageRequest):
    return video_service.analyze_dataset_image(
        rel_path=req.rel_path,
        model_type=req.model_type,
        conf=req.conf,
        enhance_mode=req.enhance_mode,
        clahe=req.clahe,
        sharpen_strength=req.sharpen_strength,
        deblur_mild=req.deblur_mild,
        blur_threshold=req.blur_threshold,
        include_osha_guidance=req.include_osha_guidance,
    )


@router.post("/process-lecture", dependencies=[Depends(enforce_heavy_rate_limit)])
def process_lecture(req: VideoProcessLectureRequest):
    return video_service.process_lecture_video(
        filename=req.filename,
        clean_audio=req.clean_audio,
        highpass_hz=req.highpass_hz,
        hum_freq_hz=req.hum_freq_hz,
        denoise_mode=req.denoise_mode,
        vad_filter=req.vad_filter,
    )


@router.post("/ask", dependencies=[Depends(enforce_heavy_rate_limit)])
def ask_video(req: VideoAskRequest):
    return video_service.ask_video(
        question=req.question,
        lecture=req.lecture,
        analysis_id=req.analysis_id,
        k=req.k,
    )

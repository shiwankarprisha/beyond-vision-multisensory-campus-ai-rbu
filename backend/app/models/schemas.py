"""Pydantic request/response models aligned with BeyondVision_Frontend."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RE_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=2, max_length=160)
    password: str = Field(..., min_length=1, max_length=200)
    remember_me: bool = False


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not RE_EMAIL.match(cleaned):
            raise ValueError("Please enter a valid email address.")
        return cleaned


class VerifyOtpRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    otp: str = Field(..., min_length=6, max_length=6)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not RE_EMAIL.match(cleaned):
            raise ValueError("Please enter a valid email address.")
        return cleaned

    @field_validator("otp")
    @classmethod
    def check_otp(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned.isdigit() or len(cleaned) != 6:
            raise ValueError("Verification code must be a 6-digit number.")
        return cleaned


class ResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    reset_token: str = Field(..., min_length=16, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=200)
    confirm_password: str = Field(..., min_length=8, max_length=200)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not RE_EMAIL.match(cleaned):
            raise ValueError("Please enter a valid email address.")
        return cleaned


class SettingsPayload(BaseModel):
    whisper_model: Literal["tiny", "base", "small", "medium"] = "small"
    yolo_confidence: float = Field(0.4, ge=0.05, le=0.95)
    video_frame_interval_s: float = Field(2.0, ge=0.5, le=30.0)
    text_top_k: int = Field(5, ge=1, le=12)


class AudioProcessRequest(BaseModel):
    stem: str = Field(..., min_length=1)
    model_name: Literal["tiny", "base", "small", "medium"] = "small"
    denoise: bool = False
    highpass_hz: int = Field(85, ge=0, le=300)
    hum_freq_hz: Literal["auto", 0, 50, 60] = "auto"
    denoise_mode: Literal["off", "light", "adaptive"] = "off"
    vad_filter: bool = True
    steps: list[Literal["preprocess", "transcribe", "summarize"]] = [
        "preprocess",
        "transcribe",
        "summarize",
    ]
    force: bool = True


class AudioAskRequest(BaseModel):
    stem: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)


class AudioWerRequest(BaseModel):
    stem: str = Field(..., min_length=1)
    reference_text: str | None = None
    start: float = Field(0.0, ge=0.0)
    end: float = Field(90.0, gt=0.0)


class VideoAnalyzeYoloRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    model_type: Literal["sports", "ppe"] = "sports"
    conf: float | None = Field(default=None, ge=0.05, le=0.95)
    interval_s: float = Field(2.0, ge=0.5, le=30.0)
    max_frames: int = Field(24, ge=1, le=60)
    enhance_mode: Literal["off", "auto", "always"] | None = None
    clahe: bool = True
    sharpen_strength: float = Field(0.6, ge=0.0, le=1.5)
    deblur_mild: bool = False
    blur_threshold: float = Field(80.0, ge=10.0, le=500.0)
    include_osha_guidance: bool = True


class VideoAnalyzeDatasetImageRequest(BaseModel):
    rel_path: str = Field(..., min_length=1)
    model_type: Literal["sports", "ppe"] = "sports"
    conf: float | None = Field(default=None, ge=0.05, le=0.95)
    enhance_mode: Literal["off", "auto", "always"] | None = None
    clahe: bool = True
    sharpen_strength: float = Field(0.6, ge=0.0, le=1.5)
    deblur_mild: bool = False
    blur_threshold: float = Field(80.0, ge=10.0, le=500.0)
    include_osha_guidance: bool = True


class VideoProcessLectureRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    clean_audio: bool = True
    highpass_hz: int = Field(85, ge=0, le=300)
    hum_freq_hz: Literal["auto", 0, 50, 60] = "auto"
    denoise_mode: Literal["off", "light", "adaptive"] = "off"
    vad_filter: bool = True


class VideoAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    lecture: str | None = None
    analysis_id: str | None = None
    k: int = Field(5, ge=1, le=12)


class TextSummarizeRequest(BaseModel):
    document_name: str = Field(..., min_length=1)
    mode: Literal["summary", "key_points", "study_notes"] = "summary"
    section_query: str | None = None


class TextAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=12)


class TextCrossReasonRequest(BaseModel):
    question: str = Field(..., min_length=1)


class ReviewedPagePayload(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str = Field(...)
    extraction_source: str = "rapidocr_printed"
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class TextIndexReviewedRequest(BaseModel):
    document_name: str = Field(..., min_length=1, max_length=200)
    doc_type: str = Field("uploaded_document", min_length=1, max_length=80)
    file_name: str | None = None
    ocr_mode: str = "auto"
    pages: list[ReviewedPagePayload] = Field(..., min_length=1)


class SensorPredictRequest(BaseModel):
    temp_avg: float = Field(..., ge=-20.0, le=80.0)
    light_avg: float = Field(..., ge=0.0, le=5000.0)
    sound_avg: float = Field(..., ge=0.0, le=200.0)
    S5_CO2: float = Field(..., ge=0.0, le=10000.0)
    S5_CO2_Slope: float = Field(..., ge=-100.0, le=100.0)
    pir_any: bool = False
    hour: int = Field(..., ge=0, le=23)


class CrossModalAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    modalities: list[Literal["audio", "video", "text", "sensor"]] = Field(
        default_factory=lambda: ["audio", "video", "text", "sensor"],
        min_length=1,
    )

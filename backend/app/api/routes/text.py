"""Text Intelligence API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app.models.schemas import (
    TextAskRequest,
    TextCrossReasonRequest,
    TextIndexReviewedRequest,
    TextSummarizeRequest,
)
from app.services import auth_service, text_service
from app.utils.rate_limiter import enforce_heavy_rate_limit

router = APIRouter(
    prefix="/api/text",
    tags=["text"],
    dependencies=[Depends(auth_service.require_authenticated_user)],
)


@router.get("/overview")
def text_overview():
    return text_service.get_overview()


@router.get("/document")
def text_document_detail(name: str = Query(..., min_length=1)):
    return text_service.get_document_detail(name)


@router.post("/ocr-extract", dependencies=[Depends(enforce_heavy_rate_limit)])
async def extract_text_for_review(
    file: UploadFile = File(...),
    doc_type: str = Form("uploaded_document"),
    ocr_mode: str = Form("auto"),
    enhance_ocr: bool = Form(True),
):
    return await text_service.extract_document_for_review(
        file,
        doc_type=doc_type,
        ocr_mode=ocr_mode,
        enhance_ocr=enhance_ocr,
    )


@router.post("/index-reviewed", dependencies=[Depends(enforce_heavy_rate_limit)])
def index_reviewed_text_doc(req: TextIndexReviewedRequest):
    return text_service.index_reviewed_document(req)


@router.post("/upload", dependencies=[Depends(enforce_heavy_rate_limit)])
async def upload_text_doc(
    file: UploadFile = File(...),
    doc_type: str = Form("uploaded_document"),
    ocr_mode: str = Form("auto"),
    enhance_ocr: bool = Form(True),
):
    return await text_service.upload_and_index(
        file,
        doc_type=doc_type,
        ocr_mode=ocr_mode,
        enhance_ocr=enhance_ocr,
    )


@router.post("/summarize", dependencies=[Depends(enforce_heavy_rate_limit)])
def summarize_text_doc(req: TextSummarizeRequest):
    return text_service.summarize_document(
        document_name=req.document_name,
        mode=req.mode,
        section_query=req.section_query,
    )


@router.post("/ask", dependencies=[Depends(enforce_heavy_rate_limit)])
def ask_text_docs(req: TextAskRequest):
    return text_service.ask_documents(question=req.question, top_k=req.top_k)


@router.post("/cross-reason", dependencies=[Depends(enforce_heavy_rate_limit)])
def cross_reason_text(req: TextCrossReasonRequest):
    return text_service.cross_reason(question=req.question)

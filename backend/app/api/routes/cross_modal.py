"""Cross-Modal Assistant API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.state import clear_cross_modal_history, get_cross_modal_history
from app.models.schemas import CrossModalAskRequest
from app.services import auth_service, cross_modal_service
from app.utils.rate_limiter import enforce_heavy_rate_limit

router = APIRouter(
    prefix="/api/cross-modal",
    tags=["cross-modal"],
    dependencies=[Depends(auth_service.require_authenticated_user)],
)


@router.get("/history")
def read_history():
    return get_cross_modal_history()


@router.post("/ask", dependencies=[Depends(enforce_heavy_rate_limit)])
def ask_cross_modal(req: CrossModalAskRequest):
    return cross_modal_service.ask_cross_modal(
        question=req.question,
        modalities=req.modalities,
    )


@router.delete("/history")
def delete_history():
    clear_cross_modal_history()
    return {"cleared": True}

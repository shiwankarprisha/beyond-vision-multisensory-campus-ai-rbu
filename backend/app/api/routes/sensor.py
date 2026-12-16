"""Sensor Intelligence API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.models.schemas import SensorPredictRequest
from app.services import auth_service, sensor_service

router = APIRouter(
    prefix="/api/sensor",
    tags=["sensor"],
    dependencies=[Depends(auth_service.require_authenticated_user)],
)


@router.get("/overview")
def sensor_overview(
    dataset_id: str = Query("Occupancy_Estimation.csv"),
    test_pct: int = Query(20, ge=5, le=50),
):
    return sensor_service.get_overview(dataset_id=dataset_id, test_pct=test_pct)


@router.post("/upload")
async def upload_sensor_dataset(file: UploadFile = File(...)):
    return await sensor_service.handle_upload(file)


@router.post("/predict")
def predict_sensor_occupancy(req: SensorPredictRequest):
    return sensor_service.predict_occupancy(req.model_dump())

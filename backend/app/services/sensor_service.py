"""Sensor Intelligence service wrapping IoT sensor/train_occupancy.py & test_app.py."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.core.config import SENSOR_MODULE_DIR, SENSOR_UPLOAD_DIR
from app.core.state import log_activity
from app.utils.file_validation import save_validated_upload

REQUIRED_CSV_COLS = [
    "Date",
    "Time",
    "S1_Temp",
    "S2_Temp",
    "S3_Temp",
    "S4_Temp",
    "S1_Light",
    "S2_Light",
    "S3_Light",
    "S4_Light",
    "S1_Sound",
    "S2_Sound",
    "S3_Sound",
    "S4_Sound",
    "S5_CO2",
    "S5_CO2_Slope",
    "S6_PIR",
    "S7_PIR",
    "Room_Occupancy_Count",
]

PRESETS = {
    "Empty room (night)": {
        "temp_avg": 24.6,
        "light_avg": 0.0,
        "sound_avg": 0.04,
        "S5_CO2": 390.0,
        "S5_CO2_Slope": 0.0,
        "pir_any": False,
        "hour": 2,
    },
    "Lecture in progress": {
        "temp_avg": 26.8,
        "light_avg": 180.0,
        "sound_avg": 1.8,
        "S5_CO2": 950.0,
        "S5_CO2_Slope": 2.5,
        "pir_any": True,
        "hour": 11,
    },
    "Just left": {
        "temp_avg": 26.2,
        "light_avg": 8.0,
        "sound_avg": 0.12,
        "S5_CO2": 820.0,
        "S5_CO2_Slope": -3.5,
        "pir_any": False,
        "hour": 17,
    },
}

_MODEL_CACHE: dict[str, Any] = {}
_DF_CACHE: dict[str, pd.DataFrame] = {}


def _model_path() -> Path:
    return SENSOR_MODULE_DIR / "models" / "occupancy_rf.pkl"


def _load_bundle() -> dict[str, Any]:
    if "bundle" not in _MODEL_CACHE:
        mp = _model_path()
        if not mp.exists():
            raise HTTPException(
                status_code=503,
                detail="Sensor Random Forest model (occupancy_rf.pkl) is not trained yet.",
            )
        _MODEL_CACHE["bundle"] = joblib.load(mp)
    return _MODEL_CACHE["bundle"]


def list_datasets() -> list[str]:
    names: list[str] = []
    default_csv = SENSOR_MODULE_DIR / "Occupancy_Estimation.csv"
    if default_csv.exists():
        names.append(default_csv.name)
    for p in sorted(SENSOR_UPLOAD_DIR.iterdir()):
        if p.suffix.lower() in {".csv", ".xlsx", ".xls"} and p.name not in names:
            names.append(p.name)
    return names


def _resolve_dataset_path(dataset_id: str) -> Path:
    uploaded = SENSOR_UPLOAD_DIR / Path(dataset_id).name
    if uploaded.exists():
        return uploaded
    base = SENSOR_MODULE_DIR / Path(dataset_id).name
    if base.exists():
        return base
    raise HTTPException(status_code=404, detail=f"Sensor dataset '{dataset_id}' not found.")


def _preprocess_df(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_CSV_COLS if c not in raw.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset is missing required columns: {missing}",
        )
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str))
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates()
    df["temp_avg"] = df[[f"S{i}_Temp" for i in range(1, 5)]].mean(axis=1)
    df["light_avg"] = df[[f"S{i}_Light" for i in range(1, 5)]].mean(axis=1)
    df["sound_avg"] = df[[f"S{i}_Sound" for i in range(1, 5)]].mean(axis=1)
    df["pir_any"] = ((df["S6_PIR"] + df["S7_PIR"]) > 0).astype(int)
    df["hour"] = df["timestamp"].dt.hour
    df["occupied"] = (df["Room_Occupancy_Count"] > 0).astype(int)
    return df


def load_dataset(dataset_id: str = "Occupancy_Estimation.csv") -> pd.DataFrame:
    path = _resolve_dataset_path(dataset_id)
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in _DF_CACHE:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            raw = pd.read_excel(path)
        else:
            raw = pd.read_csv(path)
        _DF_CACHE[key] = _preprocess_df(raw)
    return _DF_CACHE[key]


def _downsample(df: pd.DataFrame, max_points: int = 180) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    idx = np.linspace(0, len(df) - 1, max_points, dtype=int)
    return df.iloc[idx]


def _compute_anomalies(df: pd.DataFrame) -> list[dict[str, Any]]:
    checks = [
        ("Elevated CO2 (> 800 ppm)", df["S5_CO2"] > 800, "S5_CO2", "ppm"),
        ("Rapid CO2 Rise (Slope > 2.0)", df["S5_CO2_Slope"] > 2.0, "S5_CO2_Slope", ""),
        ("High Ambient Sound (> 1.5)", df["sound_avg"] > 1.5, "sound_avg", ""),
        ("Elevated Temperature (> 27.5 °C)", df["temp_avg"] > 27.5, "temp_avg", "°C"),
    ]
    out: list[dict[str, Any]] = []
    n = max(len(df), 1)
    for label, mask, col, unit in checks:
        sub = df.loc[mask]
        if sub.empty:
            continue
        peak_idx = sub[col].idxmax()
        peak_row = df.loc[peak_idx]
        peak_val = round(float(peak_row[col]), 2)
        out.append(
            {
                "type": label,
                "occurrences": int(len(sub)),
                "percent_of_rows": round(len(sub) / n * 100.0, 2),
                "peak_value": f"{peak_val} {unit}".strip(),
                "peak_timestamp": peak_row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                "occupancy_at_peak": int(peak_row["Room_Occupancy_Count"]),
            }
        )
    return out


def get_overview(
    dataset_id: str = "Occupancy_Estimation.csv",
    test_pct: int = 20,
) -> dict[str, Any]:
    bundle = _load_bundle()
    clf_occ = bundle["occupied"]
    clf_cnt = bundle["count"]
    features = list(bundle["features"])

    df = load_dataset(dataset_id)
    n = len(df)
    pct = max(5, min(50, int(test_pct)))
    take = max(1, int(round(n * pct / 100.0)))
    test = df.iloc[-take:].copy()

    X = test[features]
    y_occ = test["occupied"].astype(int)
    pred_occ = clf_occ.predict(X)
    y_cnt = test["Room_Occupancy_Count"].astype(int)
    pred_cnt = clf_cnt.predict(X)
    cm = confusion_matrix(y_occ, pred_occ, labels=[0, 1]).tolist()

    anomalies = _compute_anomalies(df)

    ts_sample = _downsample(df, 180)
    time_series = [
        {
            "timestamp": row.timestamp.strftime("%m-%d %H:%M"),
            "S5_CO2": round(float(row.S5_CO2), 1),
            "occupancy_count": int(row.Room_Occupancy_Count),
        }
        for row in ts_sample.itertuples()
    ]

    hourly_grp = (
        df.groupby("hour")
        .agg(occupancy_pct=("occupied", "mean"), temp_avg=("temp_avg", "mean"))
        .reset_index()
    )
    hourly = [
        {
            "hour": int(r.hour),
            "occupancy_pct": round(float(r.occupancy_pct) * 100.0, 1),
            "temp_avg": round(float(r.temp_avg), 2),
        }
        for r in hourly_grp.itertuples()
    ]

    eval_df = test.assign(predicted_occupied=pred_occ)
    eval_sample = _downsample(eval_df, 180)
    evaluation_series = [
        {
            "timestamp": row.timestamp.strftime("%m-%d %H:%M"),
            "actual_occupied": int(row.occupied),
            "predicted_occupied": int(row.predicted_occupied),
        }
        for row in eval_sample.itertuples()
    ]

    feat_imps = sorted(
        [
            {"feature": f, "importance": round(float(imp), 4)}
            for f, imp in zip(features, clf_occ.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    return {
        "dataset_id": dataset_id,
        "available_datasets": list_datasets(),
        "counts": {
            "total_records": int(n),
            "anomaly_categories_triggered": len(anomalies),
            "test_rows_evaluated": int(len(test)),
        },
        "date_range": {
            "start": df["timestamp"].min().isoformat(),
            "end": df["timestamp"].max().isoformat(),
        },
        "summary_stats": {
            "occupied_rate_pct": round(float(df["occupied"].mean()) * 100.0, 1),
            "temp_avg": {
                "mean": round(float(df["temp_avg"].mean()), 2),
                "min": round(float(df["temp_avg"].min()), 2),
                "max": round(float(df["temp_avg"].max()), 2),
            },
            "S5_CO2": {
                "mean": round(float(df["S5_CO2"].mean()), 1),
                "min": round(float(df["S5_CO2"].min()), 1),
                "max": round(float(df["S5_CO2"].max()), 1),
            },
            "light_avg": {"mean": round(float(df["light_avg"].mean()), 1)},
            "sound_avg": {"mean": round(float(df["sound_avg"].mean()), 3)},
        },
        "evaluation": {
            "accuracy": round(float(accuracy_score(y_occ, pred_occ)), 4),
            "precision_occupied": round(
                float(precision_score(y_occ, pred_occ, pos_label=1, zero_division=0)),
                4,
            ),
            "recall_occupied": round(
                float(recall_score(y_occ, pred_occ, pos_label=1, zero_division=0)),
                4,
            ),
            "f1_occupied": round(
                float(f1_score(y_occ, pred_occ, pos_label=1, zero_division=0)),
                4,
            ),
            "count_accuracy": round(float(accuracy_score(y_cnt, pred_cnt)), 4),
            "confusion_matrix": cm,
        },
        "feature_importances": feat_imps,
        "presets": PRESETS,
        "charts": {
            "time_series": time_series,
            "hourly": hourly,
            "evaluation_series": evaluation_series,
        },
        "anomalies": anomalies,
    }


async def handle_upload(upload: UploadFile) -> dict[str, Any]:
    dest, size = await save_validated_upload(
        upload,
        dest_dir=SENSOR_UPLOAD_DIR,
        allowed_extensions={".csv", ".xlsx", ".xls"},
    )
    try:
        df = load_dataset(dest.name)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid sensor file: {exc}") from exc

    log_activity("sensor", "upload", f"Uploaded {dest.name} ({len(df)} rows)")
    return {"dataset_id": dest.name, "rows": int(len(df)), "size_bytes": size}


def predict_occupancy(payload: dict[str, Any]) -> dict[str, Any]:
    bundle = _load_bundle()
    clf_occ = bundle["occupied"]
    clf_cnt = bundle["count"]
    features = list(bundle["features"])

    row = {
        "temp_avg": float(payload["temp_avg"]),
        "light_avg": float(payload["light_avg"]),
        "sound_avg": float(payload["sound_avg"]),
        "S5_CO2": float(payload["S5_CO2"]),
        "S5_CO2_Slope": float(payload["S5_CO2_Slope"]),
        "pir_any": int(bool(payload["pir_any"])),
        "hour": int(payload["hour"]),
    }
    X = pd.DataFrame([row], columns=features)

    occ_pred = int(clf_occ.predict(X)[0])
    occ_proba = clf_occ.predict_proba(X)[0]
    occ_classes = list(clf_occ.classes_)
    p_occ = float(occ_proba[occ_classes.index(1)]) if 1 in occ_classes else 0.0
    p_empty = float(occ_proba[occ_classes.index(0)]) if 0 in occ_classes else 0.0

    cnt_pred = int(clf_cnt.predict(X)[0])
    cnt_proba = clf_cnt.predict_proba(X)[0]
    count_probs = [
        {"people": int(cls), "probability": round(float(prob), 4)}
        for cls, prob in zip(clf_cnt.classes_, cnt_proba)
    ]

    label = "Occupied" if occ_pred == 1 else "Empty"
    confidence = round(p_occ if occ_pred == 1 else p_empty, 4)
    log_activity(
        "sensor",
        "predict",
        f"RF predicted {label} ({cnt_pred} people, CO2={row['S5_CO2']} ppm)",
    )
    return {
        "label": label,
        "predicted_people_count": cnt_pred,
        "confidence": confidence,
        "prob_occupied": round(p_occ, 4),
        "count_probabilities": count_probs,
    }


def get_cross_modal_evidence() -> dict[str, Any]:
    """Return grounded summary findings from Occupancy_Estimation.csv for Cross-Modal AI."""
    try:
        ov = get_overview()
    except Exception as exc:
        return {"available": False, "error": str(exc), "summary_findings": []}

    stats = ov["summary_stats"]
    anomalies = ov["anomalies"]
    findings = [
        (
            f"UCI Room Occupancy dataset ({ov['counts']['total_records']} readings, "
            f"{ov['date_range']['start'][:10]} to {ov['date_range']['end'][:10]}): "
            f"occupied rate {stats['occupied_rate_pct']}%, mean CO2 {stats['S5_CO2']['mean']} ppm "
            f"(range {stats['S5_CO2']['min']}–{stats['S5_CO2']['max']} ppm), "
            f"mean temperature {stats['temp_avg']['mean']} °C (max {stats['temp_avg']['max']} °C)."
        )
    ]
    for a in anomalies[:3]:
        findings.append(
            f"{a['type']}: {a['occurrences']} rows ({a['percent_of_rows']}%), "
            f"peak {a['peak_value']} at {a['peak_timestamp']} (occupancy={a['occupancy_at_peak']})."
        )
    findings.append(
        f"Random Forest occupancy model accuracy: {ov['evaluation']['accuracy'] * 100:.1f}% "
        f"(people count accuracy {ov['evaluation']['count_accuracy'] * 100:.1f}%)."
    )
    return {"available": True, "summary_findings": findings, "stats": stats}

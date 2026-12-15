"""FastAPI application for Urban Water Leakage & Demand Intelligence."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.db import PROJECT_ROOT, get_db, get_session_factory, init_db
from backend.models import AnomalyAlert, DemandForecast, TelemetryRecord, WorkOrder, Zone
from backend.schemas import (
    AnomalyScanRequest,
    ForecastModelChoice,
    ForecastRunRequest,
    TelemetryBatchIn,
    WorkOrderCreate,
    WorkOrderStatusUpdate,
)
from backend.services.demand_forecaster import forecast_zone_demand
from backend.services.etl import build_hourly_features, clean_telemetry
from backend.services.intelligence import (
    bootstrap_database,
    build_zone_status_summaries,
    create_work_order,
    ingest_telemetry_dataframe,
    load_telemetry_dataframe,
    run_and_persist_anomaly_scan,
    run_and_persist_forecasts,
    transition_work_order_status,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"


def initialize_application_state() -> None:
    """Idempotently initialize tables and seed baseline telemetry when empty."""
    init_db()
    factory = get_session_factory()
    with factory() as db:
        bootstrap_database(db)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """FastAPI lifespan hook initializing DB schema and baseline data."""
    initialize_application_state()
    yield


app = FastAPI(
    title="Urban Water Leakage & Demand Intelligence",
    description="Hydraulic telemetry ETL, IsolationForest/Z-score leak detection, demand forecasting, and work-order dispatch.",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _serialize_anomaly(alert: AnomalyAlert) -> dict:
    return {
        "id": alert.id,
        "zone_id": alert.zone_id,
        "detected_at": alert.detected_at.isoformat(),
        "severity": alert.severity,
        "anomaly_score": alert.anomaly_score,
        "z_score": alert.z_score,
        "night_to_day_ratio": alert.night_to_day_ratio,
        "pressure_drop_bar": alert.pressure_drop_bar,
        "estimated_loss_m3_day": alert.estimated_loss_m3_day,
        "probable_cause": alert.probable_cause,
        "evidence_summary": alert.evidence_summary,
        "status": alert.status,
        "created_at": alert.created_at.isoformat(),
    }


def _serialize_work_order(order: WorkOrder) -> dict:
    return {
        "id": order.id,
        "zone_id": order.zone_id,
        "anomaly_id": order.anomaly_id,
        "title": order.title,
        "description": order.description,
        "priority": order.priority,
        "status": order.status,
        "assigned_crew": order.assigned_crew,
        "created_at": order.created_at.isoformat(),
        "dispatched_at": order.dispatched_at.isoformat() if order.dispatched_at else None,
        "repaired_at": order.repaired_at.isoformat() if order.repaired_at else None,
        "resolution_notes": order.resolution_notes,
    }


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the interactive Urban Water Intelligence web UI."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend index.html not found.")
    return FileResponse(index_file)


@app.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    """Service & database health probe."""
    zone_count = db.scalar(select(func.count(Zone.zone_id))) or 0
    telemetry_count = db.scalar(select(func.count(TelemetryRecord.id))) or 0
    return {
        "status": "ok",
        "service": "Urban Water Leakage & Demand Intelligence",
        "zones_count": int(zone_count),
        "telemetry_records": int(telemetry_count),
    }


@app.get("/api/kpis")
def get_kpis(db: Session = Depends(get_db)) -> dict:
    """Return municipal network KPI summary."""
    zones = build_zone_status_summaries(db)
    total_zones = len(zones)
    at_risk_zones = sum(1 for z in zones if z["risk_status"] in {"medium", "high", "critical"})
    critical_zones = sum(1 for z in zones if z["risk_status"] == "critical")
    est_loss_m3_day = round(sum(float(z["estimated_loss_m3_day"]) for z in zones), 2)
    avg_pressure = (
        round(sum(float(z["latest_pressure_bar"]) for z in zones) / total_zones, 2)
        if total_zones > 0
        else 0.0
    )

    active_anomalies = db.scalar(
        select(func.count(AnomalyAlert.id)).where(AnomalyAlert.status == "active")
    ) or 0
    open_orders = db.scalar(select(func.count(WorkOrder.id)).where(WorkOrder.status == "open")) or 0
    dispatched_orders = db.scalar(
        select(func.count(WorkOrder.id)).where(WorkOrder.status == "dispatched")
    ) or 0
    repaired_orders = db.scalar(select(func.count(WorkOrder.id)).where(WorkOrder.status == "repaired")) or 0

    # Latest forecast per zone summed for next-day network demand
    latest_forecasts = db.scalars(
        select(DemandForecast).order_by(DemandForecast.forecast_date.desc(), DemandForecast.id.desc())
    ).all()
    seen_zones: set[str] = set()
    next_day_network_demand = 0.0
    for fc in latest_forecasts:
        if fc.zone_id not in seen_zones:
            seen_zones.add(fc.zone_id)
            next_day_network_demand += float(fc.predicted_demand_m3)

    return {
        "total_zones": total_zones,
        "at_risk_zones": at_risk_zones,
        "critical_zones": critical_zones,
        "active_anomalies": int(active_anomalies),
        "open_work_orders": int(open_orders),
        "dispatched_work_orders": int(dispatched_orders),
        "repaired_work_orders": int(repaired_orders),
        "estimated_water_loss_m3_day": est_loss_m3_day,
        "avg_network_pressure_bar": avg_pressure,
        "next_day_network_demand_m3": round(next_day_network_demand, 2),
    }


@app.get("/api/zones")
def list_zones(db: Session = Depends(get_db)) -> dict:
    """List all monitored zones with current hydraulic risk status."""
    return {"zones": build_zone_status_summaries(db)}


@app.get("/api/zones/{zone_id}/telemetry")
def get_zone_telemetry(
    zone_id: str,
    hours: int = Query(default=72, ge=6, le=720),
    db: Session = Depends(get_db),
) -> dict:
    """Return cleaned hourly telemetry and rolling baselines for a specific zone."""
    normalized = zone_id.strip().upper()
    zone = db.get(Zone, normalized)
    if zone is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Zone '{normalized}' not found.")

    df = load_telemetry_dataframe(db, zone_id=normalized)
    if df.empty:
        return {"zone_id": normalized, "zone_name": zone.zone_name, "records": []}

    cleaned = clean_telemetry(df)
    featured = build_hourly_features(cleaned).tail(hours)
    records = [
        {
            "timestamp": pd.Timestamp(row.timestamp).isoformat(),
            "flow_m3h": round(float(row.flow_m3h), 3),
            "flow_baseline_7d": round(float(row.flow_baseline_7d), 3),
            "hour_flow_med": round(float(row.hour_flow_med), 3),
            "pressure_bar": round(float(row.pressure_bar), 3),
            "pressure_drop_bar": round(float(row.pressure_drop_bar), 3),
            "diurnal_zscore": round(float(row.diurnal_zscore), 3),
            "rolling_zscore": round(float(row.rolling_zscore), 3),
            "temperature_c": round(float(row.temperature_c), 2),
        }
        for row in featured.itertuples(index=False)
    ]
    return {
        "zone_id": normalized,
        "zone_name": zone.zone_name,
        "zone_type": zone.zone_type,
        "records": records,
    }


@app.post("/api/telemetry/ingest", status_code=status.HTTP_201_CREATED)
def ingest_telemetry(payload: TelemetryBatchIn, db: Session = Depends(get_db)) -> dict:
    """Ingest hourly telemetry batch via JSON, run ETL cleaner, and optionally scan anomalies."""
    raw_df = pd.DataFrame([item.model_dump() for item in payload.records])
    try:
        ingest_summary = ingest_telemetry_dataframe(db, raw_df)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    scan_results = []
    if payload.run_anomaly_scan:
        for zid in ingest_summary["zones_touched"]:
            scan_results.extend(run_and_persist_anomaly_scan(db, zone_id=zid))

    return {
        "ingestion": ingest_summary,
        "anomaly_scan": scan_results,
    }


@app.post("/api/telemetry/upload-csv", status_code=status.HTTP_201_CREATED)
async def upload_telemetry_csv(
    file: UploadFile = File(...),
    run_anomaly_scan: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Upload a telemetry CSV file, run ETL cleaning, and persist observations."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv telemetry files are supported.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")

    try:
        raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        ingest_summary = ingest_telemetry_dataframe(db, raw_df)
    except (ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    scan_results = []
    if run_anomaly_scan:
        for zid in ingest_summary["zones_touched"]:
            scan_results.extend(run_and_persist_anomaly_scan(db, zone_id=zid))

    return {"ingestion": ingest_summary, "anomaly_scan": scan_results}


@app.post("/api/anomalies/scan")
def scan_anomalies(
    payload: AnomalyScanRequest | None = None,
    db: Session = Depends(get_db),
) -> dict:
    """Trigger IsolationForest + rolling/diurnal Z-score anomaly detection scan."""
    req = payload or AnomalyScanRequest()
    if req.zone_id:
        normalized = req.zone_id.strip().upper()
        if db.get(Zone, normalized) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Zone '{normalized}' not found.")
    results = run_and_persist_anomaly_scan(db, zone_id=req.zone_id, window_hours=req.window_hours)
    return {
        "scanned_zones": len(results),
        "anomalies_detected": sum(1 for r in results if r["is_anomaly"]),
        "results": results,
    }


@app.get("/api/anomalies")
def list_anomalies(
    zone_id: str | None = None,
    severity: str | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> dict:
    """List persisted hydraulic anomaly alerts."""
    stmt = select(AnomalyAlert).order_by(AnomalyAlert.anomaly_score.desc(), AnomalyAlert.id.desc())
    if zone_id:
        stmt = stmt.where(AnomalyAlert.zone_id == zone_id.strip().upper())
    if severity:
        stmt = stmt.where(AnomalyAlert.severity == severity.strip().lower())
    if status_filter:
        stmt = stmt.where(AnomalyAlert.status == status_filter.strip().lower())
    alerts = db.scalars(stmt).all()
    return {"anomalies": [_serialize_anomaly(a) for a in alerts]}


@app.get("/api/work-orders")
def list_work_orders(
    zone_id: str | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> dict:
    """List field inspection & repair work orders."""
    stmt = select(WorkOrder).order_by(WorkOrder.id.desc())
    if zone_id:
        stmt = stmt.where(WorkOrder.zone_id == zone_id.strip().upper())
    if status_filter:
        stmt = stmt.where(WorkOrder.status == status_filter.strip().lower())
    orders = db.scalars(stmt).all()
    return {"work_orders": [_serialize_work_order(o) for o in orders]}


@app.post("/api/work-orders", status_code=status.HTTP_201_CREATED)
def create_inspection_work_order(
    payload: WorkOrderCreate,
    db: Session = Depends(get_db),
) -> dict:
    """Create a new inspection work order for a suspected leak zone."""
    order = create_work_order(db, payload)
    return {"work_order": _serialize_work_order(order)}


@app.patch("/api/work-orders/{order_id}/status")
def update_work_order_status_endpoint(
    order_id: int,
    payload: WorkOrderStatusUpdate,
    db: Session = Depends(get_db),
) -> dict:
    """Transition work order status (open -> dispatched -> repaired)."""
    order = transition_work_order_status(db, order_id, payload)
    return {"work_order": _serialize_work_order(order)}


@app.get("/api/forecasts")
def list_forecasts(
    model_type: ForecastModelChoice = Query(default="auto"),
    db: Session = Depends(get_db),
) -> dict:
    """Return next-day zone demand forecasts with Ridge vs RandomForest metrics."""
    df = load_telemetry_dataframe(db)
    if df.empty:
        return {"forecasts": []}
    results = forecast_zone_demand(df, model_choice=model_type)
    return {"forecasts": [r.to_dict() for r in results]}


@app.get("/api/forecasts/{zone_id}")
def get_zone_forecast(
    zone_id: str,
    model_type: ForecastModelChoice = Query(default="auto"),
    db: Session = Depends(get_db),
) -> dict:
    """Return detailed next-day forecast and historical fit for a specific zone."""
    normalized = zone_id.strip().upper()
    if db.get(Zone, normalized) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Zone '{normalized}' not found.")
    df = load_telemetry_dataframe(db, zone_id=normalized)
    results = forecast_zone_demand(df, model_choice=model_type, target_zone_id=normalized)
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No telemetry available to forecast zone '{normalized}'.",
        )
    return {"forecast": results[0].to_dict()}


@app.post("/api/forecasts/run")
def run_forecasts_endpoint(
    payload: ForecastRunRequest | None = None,
    db: Session = Depends(get_db),
) -> dict:
    """Re-train and persist next-day demand forecasts."""
    req = payload or ForecastRunRequest()
    if req.zone_id:
        normalized = req.zone_id.strip().upper()
        if db.get(Zone, normalized) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Zone '{normalized}' not found.")
    results = run_and_persist_forecasts(db, model_type=req.model_type, zone_id=req.zone_id)
    return {
        "model_type": req.model_type,
        "forecasts": [r.to_dict() for r in results],
    }

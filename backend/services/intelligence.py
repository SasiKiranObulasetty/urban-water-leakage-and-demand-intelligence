"""Application orchestration service connecting ETL, ML models, and SQLite persistence."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from backend.db import PROJECT_ROOT
from backend.models import AnomalyAlert, DemandForecast, TelemetryRecord, WorkOrder, Zone, utcnow
from backend.schemas import WorkOrderCreate, WorkOrderStatusUpdate
from backend.services.anomaly_detector import detect_zone_anomalies
from backend.services.demand_forecaster import ZoneForecastResult, forecast_zone_demand
from backend.services.etl import build_daily_zone_features, build_hourly_features, clean_telemetry
from backend.services.seed_data import ZONE_METADATA_MAP, ensure_seed_csv

DEFAULT_SEED_CSV = PROJECT_ROOT / "data" / "zone_telemetry.csv"

ALLOWED_WORK_ORDER_TRANSITIONS: dict[str, set[str]] = {
    "open": {"dispatched", "repaired"},
    "dispatched": {"repaired"},
    "repaired": set(),
}


def load_telemetry_dataframe(db: Session, zone_id: str | None = None) -> pd.DataFrame:
    """Load telemetry records joined with zone metadata into a DataFrame."""
    stmt = (
        select(
            TelemetryRecord.zone_id,
            Zone.zone_name,
            Zone.zone_type,
            TelemetryRecord.timestamp,
            TelemetryRecord.flow_m3h,
            TelemetryRecord.pressure_bar,
            TelemetryRecord.temperature_c,
            TelemetryRecord.is_holiday,
        )
        .join(Zone, Zone.zone_id == TelemetryRecord.zone_id)
        .order_by(TelemetryRecord.zone_id, TelemetryRecord.timestamp)
    )
    if zone_id:
        stmt = stmt.where(TelemetryRecord.zone_id == zone_id.strip().upper())

    rows = db.execute(stmt).all()
    if not rows:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "zone_name",
                "zone_type",
                "timestamp",
                "flow_m3h",
                "pressure_bar",
                "temperature_c",
                "is_holiday",
            ]
        )

    return pd.DataFrame(
        [
            {
                "zone_id": r.zone_id,
                "zone_name": r.zone_name,
                "zone_type": r.zone_type,
                "timestamp": r.timestamp,
                "flow_m3h": r.flow_m3h,
                "pressure_bar": r.pressure_bar,
                "temperature_c": r.temperature_c,
                "is_holiday": r.is_holiday,
            }
            for r in rows
        ]
    )


def ingest_telemetry_dataframe(db: Session, raw_df: pd.DataFrame) -> dict:
    """Clean telemetry via ETL, ensure Zone rows exist, and upsert TelemetryRecord rows."""
    cleaned = clean_telemetry(raw_df)
    zones_touched: set[str] = set()
    inserted = 0
    updated = 0

    for zone_id, grp in cleaned.groupby("zone_id", sort=True):
        zones_touched.add(zone_id)
        zone = db.get(Zone, zone_id)
        meta = ZONE_METADATA_MAP.get(zone_id)
        if zone is None:
            zone_name = meta.zone_name if meta else str(grp["zone_name"].iloc[0])
            zone_type = meta.zone_type if meta else str(grp["zone_type"].iloc[0])
            zone = Zone(
                zone_id=zone_id,
                zone_name=zone_name,
                zone_type=zone_type,
                population_served=meta.population_served if meta else 25000,
                pipe_length_km=meta.pipe_length_km if meta else 50.0,
                baseline_flow_m3h=round(float(grp["flow_m3h"].median()), 2),
                baseline_pressure_bar=round(float(grp["pressure_bar"].median()), 2),
            )
            db.add(zone)
            db.flush()

        # Fetch existing timestamps for this zone to upsert cleanly without SQLite parameter limits
        existing_rows = db.scalars(
            select(TelemetryRecord).where(TelemetryRecord.zone_id == zone_id)
        ).all()
        existing_by_ts = {rec.timestamp: rec for rec in existing_rows}

        new_rows: list[dict] = []
        for row in grp.itertuples(index=False):
            ts = pd.Timestamp(row.timestamp).to_pydatetime()
            existing = existing_by_ts.get(ts)
            if existing is not None:
                existing.flow_m3h = float(row.flow_m3h)
                existing.pressure_bar = float(row.pressure_bar)
                existing.temperature_c = float(row.temperature_c)
                existing.is_holiday = int(row.is_holiday)
                updated += 1
            else:
                new_rows.append(
                    {
                        "zone_id": zone_id,
                        "timestamp": ts,
                        "flow_m3h": float(row.flow_m3h),
                        "pressure_bar": float(row.pressure_bar),
                        "temperature_c": float(row.temperature_c),
                        "is_holiday": int(row.is_holiday),
                    }
                )
                inserted += 1

        if new_rows:
            for i in range(0, len(new_rows), 500):
                db.execute(insert(TelemetryRecord), new_rows[i : i + 500])

    db.commit()
    return {
        "zones_touched": sorted(zones_touched),
        "records_cleaned": int(len(cleaned)),
        "inserted": inserted,
        "updated": updated,
    }


def run_and_persist_anomaly_scan(
    db: Session,
    zone_id: str | None = None,
    window_hours: int = 48,
) -> list[dict]:
    """Run IsolationForest + Z-score anomaly scan and persist zone risk + alerts."""
    df = load_telemetry_dataframe(db, zone_id=zone_id)
    if df.empty:
        return []

    assessments = detect_zone_anomalies(df, window_hours=window_hours, target_zone_id=zone_id)
    now = utcnow()
    results: list[dict] = []

    for item in assessments:
        zone = db.get(Zone, item.zone_id)
        if zone is not None:
            zone.risk_score = item.anomaly_score
            zone.risk_status = item.severity
            zone.last_scanned_at = now

        if item.is_anomaly:
            # Update existing active alert for this zone if present, else create a new one
            active_alert = db.scalar(
                select(AnomalyAlert)
                .where(AnomalyAlert.zone_id == item.zone_id, AnomalyAlert.status == "active")
                .order_by(AnomalyAlert.id.desc())
            )
            if active_alert is not None:
                active_alert.detected_at = item.detected_at
                active_alert.severity = item.severity
                active_alert.anomaly_score = item.anomaly_score
                active_alert.z_score = item.max_zscore
                active_alert.night_to_day_ratio = item.night_to_day_ratio
                active_alert.pressure_drop_bar = item.pressure_drop_bar
                active_alert.estimated_loss_m3_day = item.estimated_loss_m3_day
                active_alert.probable_cause = item.probable_cause
                active_alert.evidence_summary = item.evidence_summary
            else:
                db.add(
                    AnomalyAlert(
                        zone_id=item.zone_id,
                        detected_at=item.detected_at,
                        severity=item.severity,
                        anomaly_score=item.anomaly_score,
                        z_score=item.max_zscore,
                        night_to_day_ratio=item.night_to_day_ratio,
                        pressure_drop_bar=item.pressure_drop_bar,
                        estimated_loss_m3_day=item.estimated_loss_m3_day,
                        probable_cause=item.probable_cause,
                        evidence_summary=item.evidence_summary,
                        status="active",
                    )
                )
        results.append(item.to_dict())

    db.commit()
    return results


def run_and_persist_forecasts(
    db: Session,
    model_type: str = "auto",
    zone_id: str | None = None,
) -> list[ZoneForecastResult]:
    """Compute next-day zone demand forecasts and persist latest projections."""
    df = load_telemetry_dataframe(db, zone_id=zone_id)
    if df.empty:
        return []

    forecasts = forecast_zone_demand(df, model_choice=model_type, target_zone_id=zone_id)
    for fc in forecasts:
        existing = db.scalar(
            select(DemandForecast).where(
                DemandForecast.zone_id == fc.zone_id,
                DemandForecast.forecast_date == fc.forecast_date,
            )
        )
        if existing is not None:
            existing.predicted_demand_m3 = fc.predicted_demand_m3
            existing.lower_bound_m3 = fc.lower_bound_m3
            existing.upper_bound_m3 = fc.upper_bound_m3
            existing.model_name = fc.model_used
            existing.val_mae_m3 = fc.val_mae_m3
            existing.val_mape_pct = fc.val_mape_pct
            existing.r2_score = fc.r2_score
            existing.created_at = utcnow()
        else:
            db.add(
                DemandForecast(
                    zone_id=fc.zone_id,
                    forecast_date=fc.forecast_date,
                    predicted_demand_m3=fc.predicted_demand_m3,
                    lower_bound_m3=fc.lower_bound_m3,
                    upper_bound_m3=fc.upper_bound_m3,
                    model_name=fc.model_used,
                    val_mae_m3=fc.val_mae_m3,
                    val_mape_pct=fc.val_mape_pct,
                    r2_score=fc.r2_score,
                )
            )

    db.commit()
    return forecasts


def build_zone_status_summaries(db: Session) -> list[dict]:
    """Return enriched Zone Risk Status rows combining DB state and latest hydraulic metrics."""
    zones = db.scalars(select(Zone).order_by(Zone.risk_score.desc(), Zone.zone_id)).all()
    if not zones:
        return []

    df = load_telemetry_dataframe(db)
    daily_latest: dict[str, dict] = {}
    hourly_latest: dict[str, dict] = {}

    if not df.empty:
        cleaned = clean_telemetry(df)
        hourly = build_hourly_features(cleaned)
        daily = build_daily_zone_features(hourly)

        for zid, grp in hourly.groupby("zone_id"):
            last_row = grp.sort_values("timestamp").iloc[-1]
            hourly_latest[zid] = {
                "latest_flow_m3h": round(float(last_row["flow_m3h"]), 2),
                "latest_pressure_bar": round(float(last_row["pressure_bar"]), 2),
                "latest_timestamp": pd.Timestamp(last_row["timestamp"]).isoformat(),
                "pressure_drop_bar": round(float(last_row["pressure_drop_bar"]), 3),
                "diurnal_zscore": round(float(last_row["diurnal_zscore"]), 2),
            }

        for zid, grp in daily.groupby("zone_id"):
            last_day = grp.sort_values("date_dt").iloc[-1]
            daily_latest[zid] = {
                "night_to_day_ratio": round(float(last_day["night_to_day_ratio"]), 4),
                "daily_demand_m3": round(float(last_day["total_demand_m3"]), 2),
            }

    open_orders_by_zone = dict(
        db.execute(
            select(WorkOrder.zone_id, func.count(WorkOrder.id))
            .where(WorkOrder.status.in_(["open", "dispatched"]))
            .group_by(WorkOrder.zone_id)
        ).all()
    )

    active_alerts = db.scalars(
        select(AnomalyAlert).where(AnomalyAlert.status == "active").order_by(AnomalyAlert.id.desc())
    ).all()
    alert_by_zone: dict[str, AnomalyAlert] = {}
    for alert in active_alerts:
        alert_by_zone.setdefault(alert.zone_id, alert)

    summaries: list[dict] = []
    for z in zones:
        h = hourly_latest.get(z.zone_id, {})
        d = daily_latest.get(z.zone_id, {})
        active_alert = alert_by_zone.get(z.zone_id)
        summaries.append(
            {
                "zone_id": z.zone_id,
                "zone_name": z.zone_name,
                "zone_type": z.zone_type,
                "population_served": z.population_served,
                "pipe_length_km": z.pipe_length_km,
                "baseline_flow_m3h": z.baseline_flow_m3h,
                "baseline_pressure_bar": z.baseline_pressure_bar,
                "risk_score": round(float(z.risk_score), 4),
                "risk_status": z.risk_status,
                "latest_flow_m3h": h.get("latest_flow_m3h", z.baseline_flow_m3h),
                "latest_pressure_bar": h.get("latest_pressure_bar", z.baseline_pressure_bar),
                "latest_timestamp": h.get("latest_timestamp"),
                "pressure_drop_bar": active_alert.pressure_drop_bar if active_alert else h.get("pressure_drop_bar", 0.0),
                "night_to_day_ratio": active_alert.night_to_day_ratio if active_alert else d.get("night_to_day_ratio", 0.25),
                "daily_demand_m3": d.get("daily_demand_m3", 0.0),
                "estimated_loss_m3_day": active_alert.estimated_loss_m3_day if active_alert else 0.0,
                "probable_cause": active_alert.probable_cause if active_alert else "Normal Hydraulic Operation",
                "active_work_orders": int(open_orders_by_zone.get(z.zone_id, 0)),
                "last_scanned_at": z.last_scanned_at.isoformat() if z.last_scanned_at else None,
            }
        )
    return summaries


def create_work_order(db: Session, payload: WorkOrderCreate) -> WorkOrder:
    """Create an inspection work order after verifying zone and optional anomaly exist."""
    zone = db.get(Zone, payload.zone_id)
    if zone is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Zone '{payload.zone_id}' not found.",
        )

    if payload.anomaly_id is not None:
        anomaly = db.get(AnomalyAlert, payload.anomaly_id)
        if anomaly is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Anomaly alert {payload.anomaly_id} not found.",
            )

    order = WorkOrder(
        zone_id=payload.zone_id,
        anomaly_id=payload.anomaly_id,
        title=payload.title.strip(),
        description=payload.description.strip(),
        priority=payload.priority,
        status="open",
        assigned_crew=payload.assigned_crew.strip(),
    )
    db.add(order)
    db.commit()
    db.refresh(order)
    return order


def transition_work_order_status(
    db: Session,
    order_id: int,
    update: WorkOrderStatusUpdate,
) -> WorkOrder:
    """Advance a work order through open -> dispatched -> repaired with strict state checks."""
    order = db.get(WorkOrder, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Work order {order_id} not found.",
        )

    allowed_next = ALLOWED_WORK_ORDER_TRANSITIONS.get(order.status, set())
    if update.status not in allowed_next:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid work order transition from '{order.status}' to '{update.status}'.",
        )

    now = utcnow()
    order.status = update.status
    if update.assigned_crew:
        order.assigned_crew = update.assigned_crew.strip()
    if update.resolution_notes is not None:
        order.resolution_notes = update.resolution_notes.strip()

    if update.status == "dispatched" and order.dispatched_at is None:
        order.dispatched_at = now
    elif update.status == "repaired":
        if order.dispatched_at is None:
            order.dispatched_at = now
        order.repaired_at = now
        # Resolve linked anomaly or active anomalies in that zone when repair completes
        if order.anomaly_id is not None:
            linked = db.get(AnomalyAlert, order.anomaly_id)
            if linked is not None:
                linked.status = "resolved"

    db.commit()
    db.refresh(order)
    return order


def bootstrap_database(db: Session, seed_csv_path: Path | None = None) -> None:
    """Idempotently seed telemetry, initial anomaly scan, forecasts, and initial work orders."""
    zone_count = db.scalar(select(func.count(Zone.zone_id))) or 0
    telemetry_count = db.scalar(select(func.count(TelemetryRecord.id))) or 0

    if zone_count == 0 or telemetry_count == 0:
        csv_path = ensure_seed_csv(seed_csv_path or DEFAULT_SEED_CSV)
        df = pd.read_csv(csv_path)
        ingest_telemetry_dataframe(db, df)

    anomaly_count = db.scalar(select(func.count(AnomalyAlert.id))) or 0
    if anomaly_count == 0:
        run_and_persist_anomaly_scan(db)

    forecast_count = db.scalar(select(func.count(DemandForecast.id))) or 0
    if forecast_count == 0:
        run_and_persist_forecasts(db, model_type="auto")

    work_order_count = db.scalar(select(func.count(WorkOrder.id))) or 0
    if work_order_count == 0:
        active_alerts = db.scalars(
            select(AnomalyAlert).where(AnomalyAlert.status == "active").order_by(AnomalyAlert.anomaly_score.desc())
        ).all()
        for idx, alert in enumerate(active_alerts[:2]):
            is_critical = alert.severity == "critical"
            wo = WorkOrder(
                zone_id=alert.zone_id,
                anomaly_id=alert.id,
                title=f"Acoustic & Pressure Inspection - {alert.zone_id}",
                description=f"Auto-flagged from {alert.severity.upper()} anomaly: {alert.probable_cause}",
                priority="critical" if is_critical else "high",
                status="open" if idx == 0 else "dispatched",
                assigned_crew="Rapid-Response-01" if idx == 0 else "Leak-Detection-02",
                dispatched_at=None if idx == 0 else utcnow(),
            )
            db.add(wo)
        db.commit()

"""SQLAlchemy ORM models for zones, telemetry, anomalies, work orders, and forecasts."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db import Base


def utcnow() -> datetime:
    """Return timezone-naive UTC datetime for consistent SQLite storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Zone(Base):
    """Municipal District Metered Area (DMA) water distribution zone."""

    __tablename__ = "zones"

    zone_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    zone_name: Mapped[str] = mapped_column(String(128), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(32), nullable=False, default="mixed")
    population_served: Mapped[int] = mapped_column(Integer, nullable=False, default=25000)
    pipe_length_km: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    baseline_flow_m3h: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    baseline_pressure_bar: Mapped[float] = mapped_column(Float, nullable=False, default=4.2)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    risk_status: Mapped[str] = mapped_column(String(32), nullable=False, default="normal")
    last_scanned_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    telemetry_records: Mapped[list["TelemetryRecord"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )
    anomalies: Mapped[list["AnomalyAlert"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )
    work_orders: Mapped[list["WorkOrder"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )
    forecasts: Mapped[list["DemandForecast"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )


class TelemetryRecord(Base):
    """Cleaned hourly hydraulic telemetry observation for a zone."""

    __tablename__ = "telemetry_records"
    __table_args__ = (
        UniqueConstraint("zone_id", "timestamp", name="uq_zone_timestamp"),
        Index("ix_telemetry_zone_ts", "zone_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    flow_m3h: Mapped[float] = mapped_column(Float, nullable=False)
    pressure_bar: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_c: Mapped[float] = mapped_column(Float, nullable=False, default=18.0)
    is_holiday: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    zone: Mapped["Zone"] = relationship(back_populates="telemetry_records")


class AnomalyAlert(Base):
    """Detected hydraulic leakage or pipe-burst anomaly event."""

    __tablename__ = "anomaly_alerts"
    __table_args__ = (Index("ix_anomaly_zone_status", "zone_id", "status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    severity: Mapped[str] = mapped_column(String(24), nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    z_score: Mapped[float] = mapped_column(Float, nullable=False)
    night_to_day_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    pressure_drop_bar: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_loss_m3_day: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    probable_cause: Mapped[str] = mapped_column(String(256), nullable=False)
    evidence_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    zone: Mapped["Zone"] = relationship(back_populates="anomalies")
    work_orders: Mapped[list["WorkOrder"]] = relationship(back_populates="anomaly")


class WorkOrder(Base):
    """Field crew inspection & repair work order linked to a zone/anomaly."""

    __tablename__ = "work_orders"
    __table_args__ = (Index("ix_work_order_status", "status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"), nullable=False)
    anomaly_id: Mapped[int | None] = mapped_column(
        ForeignKey("anomaly_alerts.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    priority: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="open")
    assigned_crew: Mapped[str] = mapped_column(String(64), nullable=False, default="Unassigned")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    repaired_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    resolution_notes: Mapped[str] = mapped_column(Text, nullable=False, default="")

    zone: Mapped["Zone"] = relationship(back_populates="work_orders")
    anomaly: Mapped["AnomalyAlert | None"] = relationship(back_populates="work_orders")


class DemandForecast(Base):
    """Next-day water demand prediction per zone."""

    __tablename__ = "demand_forecasts"
    __table_args__ = (
        UniqueConstraint("zone_id", "forecast_date", name="uq_zone_forecast_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"), nullable=False)
    forecast_date: Mapped[str] = mapped_column(String(16), nullable=False)
    predicted_demand_m3: Mapped[float] = mapped_column(Float, nullable=False)
    lower_bound_m3: Mapped[float] = mapped_column(Float, nullable=False)
    upper_bound_m3: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(48), nullable=False)
    val_mae_m3: Mapped[float] = mapped_column(Float, nullable=False)
    val_mape_pct: Mapped[float] = mapped_column(Float, nullable=False)
    r2_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    zone: Mapped["Zone"] = relationship(back_populates="forecasts")

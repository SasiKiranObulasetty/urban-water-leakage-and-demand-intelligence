"""Pydantic schemas for request validation and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SeverityLevel = Literal["normal", "low", "medium", "high", "critical"]
WorkOrderStatus = Literal["open", "dispatched", "repaired"]
PriorityLevel = Literal["low", "medium", "high", "critical"]
ForecastModelChoice = Literal["auto", "ridge", "random_forest"]


class TelemetryPointIn(BaseModel):
    """Single hourly telemetry reading for ingestion."""

    zone_id: str = Field(..., min_length=2, max_length=32)
    zone_name: str | None = Field(default=None, max_length=128)
    zone_type: str | None = Field(default=None, max_length=32)
    timestamp: datetime
    flow_m3h: float = Field(..., ge=-50.0, le=10000.0)
    pressure_bar: float = Field(..., ge=0.0, le=20.0)
    temperature_c: float = Field(default=18.0, ge=-30.0, le=60.0)
    is_holiday: int = Field(default=0, ge=0, le=1)

    @field_validator("zone_id")
    @classmethod
    def normalize_zone_id(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("zone_id cannot be blank")
        return cleaned


class TelemetryBatchIn(BaseModel):
    """Batch telemetry ingestion payload."""

    records: list[TelemetryPointIn] = Field(..., min_length=1, max_length=5000)
    run_anomaly_scan: bool = True


class AnomalyScanRequest(BaseModel):
    """Parameters for triggering an anomaly scan."""

    zone_id: str | None = None
    window_hours: int = Field(default=48, ge=6, le=336)


class WorkOrderCreate(BaseModel):
    """Request body to create a field inspection work order."""

    zone_id: str = Field(..., min_length=2, max_length=32)
    anomaly_id: int | None = None
    title: str = Field(..., min_length=3, max_length=160)
    description: str = Field(default="", max_length=2000)
    priority: PriorityLevel = "high"
    assigned_crew: str = Field(default="Crew-Alpha", min_length=2, max_length=64)

    @field_validator("zone_id")
    @classmethod
    def normalize_zone(cls, value: str) -> str:
        return value.strip().upper()


class WorkOrderStatusUpdate(BaseModel):
    """Request body to transition a work order status."""

    status: WorkOrderStatus
    assigned_crew: str | None = Field(default=None, min_length=2, max_length=64)
    resolution_notes: str | None = Field(default=None, max_length=2000)


class ForecastRunRequest(BaseModel):
    """Parameters for running demand forecasting."""

    model_type: ForecastModelChoice = "auto"
    zone_id: str | None = None

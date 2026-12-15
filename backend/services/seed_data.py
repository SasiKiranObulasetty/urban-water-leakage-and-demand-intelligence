"""Deterministic synthetic municipal water telemetry generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ZoneMetadata:
    """Static metadata and hydraulic baseline profile for a water zone (DMA)."""

    zone_id: str
    zone_name: str
    zone_type: str
    population_served: int
    pipe_length_km: float
    base_flow_m3h: float
    base_pressure_bar: float
    night_fraction: float


DEFAULT_ZONES: tuple[ZoneMetadata, ...] = (
    ZoneMetadata(
        zone_id="DMA-01",
        zone_name="Central Commercial District",
        zone_type="commercial",
        population_served=42000,
        pipe_length_km=68.5,
        base_flow_m3h=145.0,
        base_pressure_bar=4.6,
        night_fraction=0.22,
    ),
    ZoneMetadata(
        zone_id="DMA-02",
        zone_name="North Residential Heights",
        zone_type="residential",
        population_served=58500,
        pipe_length_km=94.2,
        base_flow_m3h=120.0,
        base_pressure_bar=4.2,
        night_fraction=0.24,
    ),
    ZoneMetadata(
        zone_id="DMA-03",
        zone_name="Industrial East Corridor",
        zone_type="industrial",
        population_served=18400,
        pipe_length_km=52.0,
        base_flow_m3h=185.0,
        base_pressure_bar=5.1,
        night_fraction=0.35,
    ),
    ZoneMetadata(
        zone_id="DMA-04",
        zone_name="Harbor Mixed-Use",
        zone_type="mixed",
        population_served=31200,
        pipe_length_km=61.4,
        base_flow_m3h=98.0,
        base_pressure_bar=4.4,
        night_fraction=0.25,
    ),
    ZoneMetadata(
        zone_id="DMA-05",
        zone_name="South Suburban Hills",
        zone_type="residential",
        population_served=36800,
        pipe_length_km=83.7,
        base_flow_m3h=86.0,
        base_pressure_bar=3.9,
        night_fraction=0.23,
    ),
)

ZONE_METADATA_MAP: dict[str, ZoneMetadata] = {z.zone_id: z for z in DEFAULT_ZONES}


def _diurnal_multiplier(hour: int, zone_type: str, is_weekend: int) -> float:
    """Compute realistic hourly demand multiplier based on hour and zone type."""
    if zone_type == "residential":
        # Morning peak 7-9, evening peak 18-21, low night flow 1-4
        profile = [
            0.26, 0.23, 0.22, 0.24, 0.30, 0.48,
            0.82, 1.32, 1.38, 1.15, 0.98, 0.94,
            0.96, 0.92, 0.90, 0.94, 1.05, 1.24,
            1.42, 1.44, 1.28, 1.04, 0.72, 0.42,
        ]
        weekend_shift = 1.05 if is_weekend else 1.0
        return profile[hour] * weekend_shift

    if zone_type == "commercial":
        profile = [
            0.22, 0.20, 0.20, 0.21, 0.25, 0.38,
            0.68, 1.08, 1.32, 1.42, 1.45, 1.40,
            1.36, 1.38, 1.35, 1.30, 1.22, 1.05,
            0.86, 0.72, 0.58, 0.46, 0.35, 0.27,
        ]
        weekend_shift = 0.78 if is_weekend else 1.0
        return profile[hour] * weekend_shift

    if zone_type == "industrial":
        profile = [
            0.36, 0.35, 0.34, 0.35, 0.42, 0.65,
            0.98, 1.22, 1.32, 1.35, 1.34, 1.30,
            1.22, 1.28, 1.32, 1.30, 1.22, 1.02,
            0.82, 0.68, 0.56, 0.48, 0.42, 0.38,
        ]
        weekend_shift = 0.82 if is_weekend else 1.0
        return profile[hour] * weekend_shift

    # mixed
    profile = [
        0.26, 0.24, 0.23, 0.24, 0.30, 0.46,
        0.78, 1.18, 1.30, 1.25, 1.18, 1.15,
        1.14, 1.12, 1.10, 1.12, 1.16, 1.22,
        1.26, 1.18, 0.98, 0.78, 0.54, 0.36,
    ]
    weekend_shift = 0.94 if is_weekend else 1.0
    return profile[hour] * weekend_shift


def generate_telemetry_dataframe(
    days: int = 30,
    end_timestamp: str = "2026-12-14T23:00:00",
    seed: int = 42,
    inject_demo_leaks: bool = True,
) -> pd.DataFrame:
    """Generate realistic multi-zone hourly flow & pressure telemetry."""
    rng = np.random.default_rng(seed)
    total_hours = days * 24
    timestamps = pd.date_range(end=pd.Timestamp(end_timestamp), periods=total_hours, freq="h")

    rows: list[dict[str, Any]] = []
    # Shared daily ambient temperature trajectory (12C - 26C)
    hour_indices = np.arange(total_hours)
    ambient_temps = (
        18.5
        + 4.5 * np.sin(2 * np.pi * (hour_indices % 24 - 8) / 24.0)
        + 2.0 * np.sin(2 * np.pi * hour_indices / (24.0 * 14.0))
        + rng.normal(0.0, 0.6, size=total_hours)
    )

    for zone in DEFAULT_ZONES:
        for idx, ts in enumerate(timestamps):
            is_weekend = 1 if ts.day_of_week >= 5 else 0
            is_holiday = 1 if (ts.month == 11 and ts.day == 26) else 0
            temp_c = float(round(ambient_temps[idx], 2))

            mult = _diurnal_multiplier(ts.hour, zone.zone_type, is_weekend or is_holiday)
            temp_factor = 1.0 + 0.006 * (temp_c - 18.0)
            noise = float(rng.normal(0.0, zone.base_flow_m3h * 0.025))
            flow = max(5.0, zone.base_flow_m3h * mult * temp_factor + noise)

            # Hydraulic head loss: higher flow slightly depresses pressure
            flow_ratio = flow / zone.base_flow_m3h
            pressure = (
                zone.base_pressure_bar
                - 0.22 * (flow_ratio - 0.8)
                + float(rng.normal(0.0, 0.035))
            )

            hours_from_end = total_hours - 1 - idx
            if inject_demo_leaks:
                # DMA-02: progressive background night-flow leak over last 72h
                if zone.zone_id == "DMA-02" and hours_from_end < 72:
                    ramp = 1.0 + (72 - hours_from_end) / 144.0
                    flow += 28.0 * ramp
                    pressure -= 0.38 * ramp

                # DMA-03: sudden main pipe burst in last 18h
                if zone.zone_id == "DMA-03" and hours_from_end < 18:
                    flow += 92.0 + float(rng.normal(0.0, 4.0))
                    pressure -= 1.38 + float(rng.normal(0.0, 0.05))

                # DMA-05: moderate pressure-driven leak over last 36h
                if zone.zone_id == "DMA-05" and hours_from_end < 36:
                    flow += 21.0
                    pressure -= 0.46

            rows.append(
                {
                    "zone_id": zone.zone_id,
                    "zone_name": zone.zone_name,
                    "zone_type": zone.zone_type,
                    "timestamp": ts.isoformat(),
                    "flow_m3h": round(float(flow), 3),
                    "pressure_bar": round(max(0.4, float(pressure)), 3),
                    "temperature_c": temp_c,
                    "is_holiday": is_holiday,
                }
            )

    df = pd.DataFrame(rows)

    # Inject a couple of minor sensor artifacts early in the series to exercise ETL cleaning
    if len(df) > 200:
        df.loc[45, "flow_m3h"] = np.nan
        df.loc[112, "pressure_bar"] = np.nan
        df.loc[180, "flow_m3h"] = -12.5  # invalid negative sensor spike

    return df


def ensure_seed_csv(csv_path: Path) -> Path:
    """Create the seed telemetry CSV if it does not already exist."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        df = generate_telemetry_dataframe()
        df.to_csv(csv_path, index=False)
    return csv_path

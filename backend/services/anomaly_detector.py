"""Hybrid IsolationForest + Rolling/Diurnal Z-Score + Hydraulic Leak Detector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from backend.services.etl import build_daily_zone_features, build_hourly_features, clean_telemetry

MODEL_FEATURES = [
    "diurnal_flow_ratio",
    "diurnal_zscore",
    "rolling_zscore",
    "pressure_drop_bar",
    "pressure_zscore",
]


@dataclass
class ZoneAnomalyAssessment:
    """Structured leakage & burst diagnostic result for a single zone."""

    zone_id: str
    is_anomaly: bool
    severity: str
    anomaly_score: float
    iso_forest_flag_rate: float
    max_zscore: float
    rolling_zscore: float
    night_to_day_ratio: float
    baseline_night_to_day_ratio: float
    pressure_drop_bar: float
    estimated_loss_m3_day: float
    probable_cause: str
    evidence_summary: str
    detected_at: datetime

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["detected_at"] = self.detected_at.isoformat()
        return payload


def _classify_severity(score: float, is_anomaly: bool) -> str:
    if not is_anomaly or score < 0.38:
        return "normal"
    if score >= 0.78:
        return "critical"
    if score >= 0.60:
        return "high"
    if score >= 0.46:
        return "medium"
    return "low"


def _infer_probable_cause(
    is_anomaly: bool,
    max_z: float,
    pressure_drop: float,
    ntd_excess: float,
    night_z: float,
) -> str:
    if not is_anomaly:
        return "Normal Hydraulic Operation"
    if max_z >= 5.0 and pressure_drop >= 0.65:
        return "Suspected Main Pipe Burst (Sharp Flow Surge + Pressure Drop)"
    if ntd_excess >= 0.06 or night_z >= 3.2:
        return "Elevated Minimum Night Flow (Subsurface Background Leak)"
    if pressure_drop >= 0.35:
        return "Pressure-Transient Leakage Event"
    return "Sustained Positive Flow Deviation"


def detect_zone_anomalies(
    raw_df: pd.DataFrame,
    window_hours: int = 48,
    target_zone_id: str | None = None,
    random_state: int = 42,
) -> list[ZoneAnomalyAssessment]:
    """Run ETL, IsolationForest, and Z-score hydraulic anomaly detection per zone."""
    cleaned = clean_telemetry(raw_df)
    hourly = build_hourly_features(cleaned)
    daily = build_daily_zone_features(hourly)

    if target_zone_id:
        normalized = target_zone_id.strip().upper()
        hourly = hourly[hourly["zone_id"] == normalized]
        daily = daily[daily["zone_id"] == normalized]

    if hourly.empty:
        return []

    assessments: list[ZoneAnomalyAssessment] = []

    for zone_id, z_hourly in hourly.groupby("zone_id", sort=True):
        z_hourly = z_hourly.sort_values("timestamp").reset_index(drop=True)
        z_daily = daily[daily["zone_id"] == zone_id].sort_values("date_dt").reset_index(drop=True)

        n_total = len(z_hourly)
        eval_len = min(window_hours, n_total)
        # Reference history excludes recent evaluation window when sufficient history exists
        ref_len = max(24, n_total - eval_len) if n_total > eval_len + 24 else n_total
        ref_df = z_hourly.iloc[:ref_len]
        eval_df = z_hourly.iloc[-eval_len:]

        x_ref = ref_df[MODEL_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        x_eval = eval_df[MODEL_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()

        # Fit RobustScaler + IsolationForest on reference hydraulic baseline
        scaler = RobustScaler()
        x_ref_scaled = scaler.fit_transform(x_ref)
        x_eval_scaled = scaler.transform(x_eval)

        iso = IsolationForest(
            n_estimators=120,
            contamination=0.04,
            random_state=random_state,
        )
        iso.fit(x_ref_scaled)

        preds = iso.predict(x_eval_scaled)
        raw_decision = -iso.decision_function(x_eval_scaled)  # higher -> more anomalous

        # Only count IsolationForest flags associated with positive flow excess or pressure drop
        excess_mask = (eval_df["diurnal_zscore"].to_numpy() > 1.8) | (
            eval_df["pressure_drop_bar"].to_numpy() > 0.22
        )
        leak_flagged = (preds == -1) & excess_mask
        iso_flag_rate = float(np.mean(leak_flagged))

        # Recent 24h peak metrics (or full eval_df if shorter)
        recent_24 = eval_df.iloc[-min(24, len(eval_df)):]
        max_diurnal_z = float(recent_24["diurnal_zscore"].quantile(0.92))
        max_rolling_z = float(recent_24["rolling_zscore"].quantile(0.92))
        effective_z = max(max_diurnal_z, max_rolling_z * 0.85)
        max_pressure_drop = float(recent_24["pressure_drop_bar"].quantile(0.90))

        night_rows = eval_df[eval_df["hour"].between(0, 4)]
        night_z = float(night_rows["diurnal_zscore"].mean()) if not night_rows.empty else 0.0

        # Night-to-day ratio comparison against zone's historical baseline
        if len(z_daily) >= 5:
            baseline_ntd = float(z_daily.iloc[:-max(1, len(z_daily) // 5)]["night_to_day_ratio"].median())
            recent_ntd = float(z_daily.iloc[-min(2, len(z_daily)):]["night_to_day_ratio"].max())
        elif not z_daily.empty:
            baseline_ntd = float(z_daily["night_to_day_ratio"].median())
            recent_ntd = float(z_daily["night_to_day_ratio"].iloc[-1])
        else:
            baseline_ntd = 0.25
            recent_ntd = 0.25
        ntd_excess = max(0.0, recent_ntd - baseline_ntd)

        # Normalize individual signals to [0, 1] for composite risk score
        z_component = float(np.clip((effective_z - 1.5) / 6.5, 0.0, 1.0))
        pressure_component = float(np.clip((max_pressure_drop - 0.12) / 1.15, 0.0, 1.0))
        ntd_component = float(np.clip(ntd_excess / 0.18, 0.0, 1.0))
        iso_decision_pos = float(np.clip(np.quantile(raw_decision[excess_mask], 0.85), 0.0, 0.4)) if np.any(excess_mask) else 0.0
        iso_component = float(np.clip(iso_flag_rate * 0.75 + iso_decision_pos * 0.75, 0.0, 1.0))

        composite_score = float(
            np.clip(
                0.35 * z_component
                + 0.28 * iso_component
                + 0.22 * pressure_component
                + 0.15 * ntd_component,
                0.0,
                1.0,
            )
        )

        # Guard against false positives on normal diurnal fluctuations
        has_hydraulic_evidence = (
            effective_z >= 2.8
            or max_pressure_drop >= 0.30
            or ntd_excess >= 0.075
            or (iso_flag_rate >= 0.25 and effective_z >= 2.2)
        )
        is_anomaly = bool(composite_score >= 0.38 and has_hydraulic_evidence)
        severity = _classify_severity(composite_score, is_anomaly)

        # Estimate daily water loss (m3/day) from positive diurnal excess over last 24h
        positive_excess = np.clip(recent_24["diurnal_flow_excess"].to_numpy(), 0.0, None)
        if is_anomaly:
            # Scale up if recent_24 has fewer than 24 hours
            scale = 24.0 / max(1, len(recent_24))
            estimated_loss = float(np.sum(positive_excess) * scale)
        else:
            estimated_loss = 0.0

        cause = _infer_probable_cause(
            is_anomaly=is_anomaly,
            max_z=effective_z,
            pressure_drop=max_pressure_drop,
            ntd_excess=ntd_excess,
            night_z=night_z,
        )

        latest_ts = pd.Timestamp(eval_df["timestamp"].iloc[-1]).to_pydatetime()
        evidence = (
            f"Diurnal Z={max_diurnal_z:.2f}, Rolling Z={max_rolling_z:.2f}, "
            f"IsoForest Flag={iso_flag_rate * 100:.0f}%, "
            f"Pressure Drop={max_pressure_drop:.2f} bar, "
            f"Night/Day Ratio={recent_ntd:.3f} (baseline {baseline_ntd:.3f})."
        )

        assessments.append(
            ZoneAnomalyAssessment(
                zone_id=zone_id,
                is_anomaly=is_anomaly,
                severity=severity,
                anomaly_score=round(composite_score, 4),
                iso_forest_flag_rate=round(iso_flag_rate, 4),
                max_zscore=round(effective_z, 3),
                rolling_zscore=round(max_rolling_z, 3),
                night_to_day_ratio=round(recent_ntd, 4),
                baseline_night_to_day_ratio=round(baseline_ntd, 4),
                pressure_drop_bar=round(max_pressure_drop, 3),
                estimated_loss_m3_day=round(estimated_loss, 2),
                probable_cause=cause,
                evidence_summary=evidence,
                detected_at=latest_ts,
            )
        )

    return assessments

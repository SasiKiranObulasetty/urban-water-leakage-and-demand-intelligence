"""Unit and ML validation tests for ETL, anomaly detection, and demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.services.anomaly_detector import detect_zone_anomalies
from backend.services.demand_forecaster import forecast_zone_demand
from backend.services.etl import build_daily_zone_features, build_hourly_features, clean_telemetry
from backend.services.seed_data import generate_telemetry_dataframe


def test_etl_cleaner_deduplicates_bounds_and_imputes() -> None:
    raw = pd.DataFrame(
        [
            {"zone_id": " dma-01 ", "timestamp": "2026-12-01T00:00:00", "flow_m3h": 50.0, "pressure_bar": 4.5},
            {"zone_id": "DMA-01", "timestamp": "2026-12-01T00:00:00", "flow_m3h": 55.0, "pressure_bar": 4.4},
            {"zone_id": "DMA-01", "timestamp": "2026-12-01T01:00:00", "flow_m3h": -15.0, "pressure_bar": np.nan},
            {"zone_id": "DMA-01", "timestamp": "2026-12-01T02:00:00", "flow_m3h": 65.0, "pressure_bar": 4.2},
            {"zone_id": "DMA-01", "timestamp": "2026-12-01T03:00:00", "flow_m3h": 70.0, "pressure_bar": 25.0},
        ]
    )

    cleaned = clean_telemetry(raw)
    assert len(cleaned) == 4
    assert cleaned["zone_id"].unique().tolist() == ["DMA-01"]
    # Duplicate timestamp keeps latest value (55.0)
    assert cleaned.loc[0, "flow_m3h"] == pytest.approx(55.0)
    # Negative glitch replaced via linear interpolation between 55.0 and 65.0
    assert cleaned.loc[1, "flow_m3h"] == pytest.approx(60.0)
    # Missing pressure interpolated between 4.4 and 4.2
    assert cleaned.loc[1, "pressure_bar"] == pytest.approx(4.3)
    # Out-of-range pressure (> 15 bar) imputed cleanly within physical bounds
    assert 0.2 <= cleaned.loc[3, "pressure_bar"] <= 15.0


def test_etl_rejects_missing_required_columns() -> None:
    bad_df = pd.DataFrame([{"zone_id": "DMA-01", "flow_m3h": 100.0}])
    with pytest.raises(ValueError, match="Missing required telemetry columns"):
        clean_telemetry(bad_df)


def test_etl_feature_engineering_night_to_day_and_lags() -> None:
    df = generate_telemetry_dataframe(days=14, inject_demo_leaks=False, seed=7)
    cleaned = clean_telemetry(df)
    hourly = build_hourly_features(cleaned)
    daily = build_daily_zone_features(hourly)

    expected_hourly_cols = {
        "hour",
        "is_night",
        "flow_baseline_7d",
        "rolling_zscore",
        "diurnal_zscore",
        "pressure_drop_bar",
    }
    assert expected_hourly_cols.issubset(set(hourly.columns))

    expected_daily_cols = {
        "total_demand_m3",
        "min_night_flow_m3h",
        "avg_day_flow_m3h",
        "night_to_day_ratio",
        "lag_1d_demand",
        "lag_7d_demand",
        "rolling_7d_demand_mean",
    }
    assert expected_daily_cols.issubset(set(daily.columns))
    assert (daily["night_to_day_ratio"] > 0.0).all()


def test_normal_usage_not_flagged_by_anomaly_engine() -> None:
    normal_df = generate_telemetry_dataframe(days=30, inject_demo_leaks=False, seed=101)
    assessments = detect_zone_anomalies(normal_df, window_hours=48)

    assert len(assessments) == 5
    for item in assessments:
        assert item.is_anomaly is False, f"False positive on normal zone {item.zone_id}: {item.evidence_summary}"
        assert item.severity == "normal"
        assert item.estimated_loss_m3_day == 0.0


def test_synthetic_burst_leak_injection_caught_by_anomaly_engine() -> None:
    df = generate_telemetry_dataframe(days=30, inject_demo_leaks=False, seed=21)
    target = "DMA-01"
    # Inject a sudden main pipe burst in the final 12 hours of DMA-01
    mask = df["zone_id"] == target
    idx_tail = df[mask].tail(12).index
    df.loc[idx_tail, "flow_m3h"] = df.loc[idx_tail, "flow_m3h"] + 105.0
    df.loc[idx_tail, "pressure_bar"] = (df.loc[idx_tail, "pressure_bar"] - 1.45).clip(lower=0.5)

    assessments = {a.zone_id: a for a in detect_zone_anomalies(df, window_hours=48)}
    burst_zone = assessments[target]

    assert burst_zone.is_anomaly is True
    assert burst_zone.severity in {"high", "critical"}
    assert burst_zone.anomaly_score >= 0.60
    assert burst_zone.max_zscore >= 4.0
    assert burst_zone.pressure_drop_bar >= 0.8
    assert burst_zone.estimated_loss_m3_day > 500.0
    assert "Burst" in burst_zone.probable_cause

    # Other unaffected zones remain normal
    for zid, res in assessments.items():
        if zid != target:
            assert res.is_anomaly is False


def test_synthetic_night_flow_leak_detected() -> None:
    df = generate_telemetry_dataframe(days=30, inject_demo_leaks=False, seed=33)
    target = "DMA-04"
    # Inject continuous +34 m3/h subsurface night-flow leak over final 60 hours
    idx_tail = df[df["zone_id"] == target].tail(60).index
    df.loc[idx_tail, "flow_m3h"] = df.loc[idx_tail, "flow_m3h"] + 34.0
    df.loc[idx_tail, "pressure_bar"] = (df.loc[idx_tail, "pressure_bar"] - 0.42).clip(lower=0.5)

    assessments = {a.zone_id: a for a in detect_zone_anomalies(df, window_hours=48)}
    leak_zone = assessments[target]

    assert leak_zone.is_anomaly is True
    assert leak_zone.severity in {"medium", "high", "critical"}
    assert leak_zone.night_to_day_ratio > leak_zone.baseline_night_to_day_ratio + 0.05
    assert leak_zone.estimated_loss_m3_day > 200.0


def test_demand_forecaster_error_bounds_ridge_and_random_forest() -> None:
    normal_df = generate_telemetry_dataframe(days=30, inject_demo_leaks=False, seed=55)

    for model_choice in ("ridge", "random_forest", "auto"):
        forecasts = forecast_zone_demand(normal_df, model_choice=model_choice)
        assert len(forecasts) == 5
        for fc in forecasts:
            assert fc.predicted_demand_m3 > 0.0
            assert fc.lower_bound_m3 < fc.predicted_demand_m3 < fc.upper_bound_m3
            # Realistic demand curve should yield tight MAPE < 12%
            assert fc.val_mape_pct < 12.0, f"{fc.zone_id} ({model_choice}) MAPE too high: {fc.val_mape_pct}%"
            assert len(fc.history) == 14
            if model_choice == "ridge":
                assert fc.model_used == "Ridge"
            elif model_choice == "random_forest":
                assert fc.model_used == "RandomForest"

# Architecture: Urban Water Leakage & Demand Intelligence

## 1. System Overview
Municipal water distribution networks suffer significant non-revenue water loss from sudden main pipe bursts and persistent subsurface night-flow leaks. This platform ingests multi-zone District Metered Area (DMA) hourly flow and pressure telemetry, runs hydraulic ETL feature engineering, detects anomalies via a hybrid **IsolationForest + Diurnal/Rolling Z-Score** pipeline, forecasts next-day zone water demand via **Ridge Regression vs. Random Forest**, and dispatches field inspection work orders (`open -> dispatched -> repaired`).

```mermaid
flowchart LR
    CSV["data/zone_telemetry.csv & Live JSON/CSV Ingest"] --> ETL["ETL Cleaner (etl.py)\nDeduplicate, Bounds Clip, Interpolate"]
    ETL --> FEAT["Hydraulic Feature Builder (etl.py)\n7d Shifted Baseline, Diurnal Z-Score,\nPressure Drop, Night-to-Day Ratio, Lags"]
    FEAT --> ANOM["Anomaly Engine (anomaly_detector.py)\nRobustScaler + IsolationForest + Hydraulic Rules"]
    FEAT --> FC["Demand Forecaster (demand_forecaster.py)\nRidge vs. RandomForest (Time-Ordered Split)"]
    ANOM --> DB["SQLite + SQLAlchemy ORM (db.py, models.py)"]
    FC --> DB
    DB --> API["FastAPI REST + Static Server (app.py)"]
    API --> UI["Operations Dashboard (frontend/)\nZone Risk, Work-Order Manager, Forecast Inspector"]
```

## 2. Data & ML Pipeline
1. **ETL Cleaning (`backend/services/etl.py`)**:
   - Normalizes `zone_id` and timestamps, sorts and deduplicates `(zone_id, timestamp)` keeping latest.
   - Enforces physical hydraulic bounds (`0 <= flow_m3h <= 5000`, `0.1 < pressure_bar <= 15.0`), replacing invalid sensor glitches with NaN and applying per-zone linear interpolation.
2. **Feature Engineering (`backend/services/etl.py`)**:
   - **Shifted Rolling Baseline**: 168-hour rolling median/mean shifted by 24 hours so acute bursts do not mask themselves in the baseline.
   - **Hour-of-Day Diurnal Baseline**: Per-`(zone_id, hour)` reference median and standard deviation for `diurnal_zscore` and `pressure_drop_bar`.
   - **Daily Aggregations**: `min_night_flow_m3h` (00:00–04:59), `avg_day_flow_m3h` (06:00–21:59), `night_to_day_ratio`, and forecast lags (`lag_1d_demand`, `lag_2d_demand`, `lag_7d_demand`, `rolling_7d_demand_mean`).
3. **Hybrid Anomaly Detection (`backend/services/anomaly_detector.py`)**:
   - Fits `RobustScaler` + `IsolationForest(n_estimators=120, contamination=0.04)` on each zone's reference history using `["diurnal_flow_ratio", "diurnal_zscore", "rolling_zscore", "pressure_drop_bar", "pressure_zscore"]`.
   - Combines IsolationForest positive-excess flag rate with diurnal/rolling Z-scores, pressure drop, and night-to-day ratio drift into a normalized `[0, 1]` risk score (`normal`, `low`, `medium`, `high`, `critical`) and estimates daily water loss (`m3/day`).
4. **Demand Forecasting (`backend/services/demand_forecaster.py`)**:
   - Evaluates `Ridge(alpha=2.0)` (with `StandardScaler`) and `RandomForestRegressor(n_estimators=100, max_depth=6)` on a time-ordered holdout validation split.
   - Automatically selects the lower-MAE model (or honors explicit user selection) and outputs a next-day forecast with a 95% residual confidence band.

## 3. API & Persistence Layer
- **SQLite + SQLAlchemy 2.x** (`backend/db.py`, `backend/models.py`): `Zone`, `TelemetryRecord`, `AnomalyAlert`, `WorkOrder`, and `DemandForecast` with foreign keys and unique constraints.
- **FastAPI** (`backend/app.py`): Lifespan initialization idempotently seeds from `data/zone_telemetry.csv`, runs initial anomaly scan & forecasts, and serves both `/api/...` routes and the static SPA at `/`.
- **Work-Order State Machine**: Strictly validates transitions (`open -> dispatched -> repaired`, or `open -> repaired`), rejecting invalid backward transitions with HTTP 400 and resolving linked anomalies upon repair.

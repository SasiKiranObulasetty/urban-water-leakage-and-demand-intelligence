# Urban Water Leakage & Demand Intelligence

A full-stack Data Engineering, Machine Learning, and Municipal Hydraulic Operations platform for detecting pipe bursts and night-flow background leaks, forecasting next-day District Metered Area (DMA) water demand, and dispatching field repair crews.

---

## Overview & Problem

Municipal water utilities lose substantial volumes of treated potable water (non-revenue water) to two distinct failure modes:
1. **Sudden Main Pipe Bursts** — acute surges in hourly flow accompanied by sharp localized pressure drops.
2. **Subsurface Background / Night-Flow Leaks** — gradual, continuous leakage that disproportionately inflates Minimum Night Flow (00:00–04:59) relative to daytime demand.

Manual threshold alarms miss progressive night-flow leaks and generate false positives during normal morning/evening diurnal peaks or warm-weather demand shifts. **Urban Water Leakage & Demand Intelligence** combines hydraulic ETL feature engineering, hybrid unsupervised anomaly detection, supervised next-day demand forecasting, and an inspection work-order dispatch workflow into a single FastAPI + SQLite + interactive web application.

## Motivation & Objectives

- **Automated Hydraulic Telemetry Cleaning**: Deduplicate, bound-check, and temporally interpolate multi-zone hourly flow (`m³/h`) and pressure (`bar`) sensor feeds.
- **Diurnal-Aware Leak Detection**: Separate normal daytime consumption peaks from genuine leakage using shifted 7-day baselines, hour-of-day diurnal Z-scores, night-to-day flow ratios, pressure drops, and `IsolationForest`.
- **Actionable Demand Forecasting**: Benchmark `Ridge` regression and `RandomForestRegressor` per DMA on lagged demand and calendar/weather features to project next-day water volume (`m³`) with confidence intervals.
- **Closed-Loop Operations UI**: Provide operators with a live Zone Risk Status table, Anomaly & Inspection Work-Order manager (`open → dispatched → repaired`), and Demand Forecast inspector.

## Key Features

- **Synthetic Multi-Zone Telemetry Seed (`data/zone_telemetry.csv`)**: 30 days of hourly telemetry across 5 municipal DMAs (`DMA-01` through `DMA-05`, 3,600 rows) modeling residential, commercial, industrial, and mixed diurnal profiles plus injected burst, night-flow, and progressive leak signatures and sensor artifacts.
- **ETL & Feature Engineering (`backend/services/etl.py`)**:
  - Physical bounds enforcement (`0 <= flow_m3h <= 5000`, `0.1 < pressure_bar <= 15.0`), duplicate removal, and per-zone linear interpolation.
  - 7-day shifted rolling baselines (to prevent acute bursts from masking themselves), hour-of-day diurnal Z-scores, pressure drop deltas, daily `night_to_day_ratio`, and multi-day demand lags (`lag_1d`, `lag_2d`, `lag_7d`, `rolling_7d_demand_mean`).
- **Hybrid Anomaly Detection (`backend/services/anomaly_detector.py`)**:
  - Fits `RobustScaler` + `IsolationForest` on each zone's reference history and combines its excess-flow flag rate with diurnal/rolling Z-scores, pressure drop, and night-to-day ratio drift into a normalized `[0, 1]` risk score (`normal`, `low`, `medium`, `high`, `critical`) and estimated daily water loss (`m³/day`).
- **Next-Day Demand Forecaster (`backend/services/demand_forecaster.py`)**:
  - Trains and evaluates `Ridge` (with `StandardScaler`) and `RandomForestRegressor` on a time-ordered holdout validation split, auto-selecting the lowest validation MAE model (or honoring manual selection) with a 95% residual confidence band.
- **FastAPI Backend & SQLite Persistence (`backend/app.py`, `backend/models.py`)**:
  - JSON batch and CSV telemetry ingestion, anomaly scan trigger, work-order lifecycle state machine (`open → dispatched → repaired` with automatic linked-anomaly resolution), demand forecast endpoints, and executive KPI summary.
- **Interactive Web Dashboard (`frontend/`)**:
  - KPI strip, filterable Zone Risk Status table, tabbed Anomaly & Work-Order manager, interactive Canvas charts for 14-day actual-vs-predicted demand and 48-hour hourly flow vs. diurnal baseline, plus a live Telemetry Ingestion / Burst Simulator modal.

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn, SQLAlchemy 2.x, Pydantic v2, SQLite
- **Data & ML**: Pandas, NumPy, scikit-learn (`IsolationForest`, `RobustScaler`, `Ridge`, `RandomForestRegressor`, `StandardScaler`)
- **Frontend**: Vanilla HTML5, CSS3, ES6 JavaScript, HTML5 Canvas charts
- **Testing & Quality**: Pytest, FastAPI `TestClient` (HTTPX) with isolated temporary SQLite databases

## Architecture

```mermaid
flowchart LR
    CSV["data/zone_telemetry.csv & Live JSON/CSV Ingest"] --> ETL["ETL Cleaner (etl.py)\nDeduplicate, Bounds Clip, Interpolate"]
    ETL --> FEAT["Feature Builder (etl.py)\n7d Shifted Baseline, Diurnal Z-Score,\nPressure Drop, Night/Day Ratio, Lags"]
    FEAT --> ANOM["Anomaly Engine (anomaly_detector.py)\nRobustScaler + IsolationForest + Hydraulic Rules"]
    FEAT --> FC["Demand Forecaster (demand_forecaster.py)\nRidge vs. RandomForest"]
    ANOM --> DB["SQLite + SQLAlchemy ORM (db.py, models.py)"]
    FC --> DB
    DB --> API["FastAPI REST + Static Host (app.py)"]
    API --> UI["Operations Dashboard (frontend/)\nZone Risk, Work Orders, Forecast Inspector"]
```

For deeper module-level notes, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Directory Structure

```text
Urban_Water_Leakage_and_Demand_Intelligence/
├── backend/
│   ├── __init__.py
│   ├── app.py                     # FastAPI app, lifespan bootstrap, REST & static routes
│   ├── db.py                      # SQLAlchemy engine, session factory, SQLite PRAGMA setup
│   ├── models.py                  # Zone, TelemetryRecord, AnomalyAlert, WorkOrder, DemandForecast
│   ├── schemas.py                 # Pydantic request validation schemas
│   └── services/
│       ├── __init__.py
│       ├── seed_data.py           # Deterministic 5-DMA hourly telemetry generator
│       ├── etl.py                 # Telemetry cleaner, rolling/diurnal baselines, daily lags
│       ├── anomaly_detector.py    # IsolationForest + Z-score + hydraulic leak detector
│       ├── demand_forecaster.py   # Ridge vs. RandomForest next-day demand forecaster
│       └── intelligence.py        # DB orchestration, ingestion, scan, forecast & WO state machine
├── frontend/
│   ├── index.html                 # Operations dashboard layout & ingestion modal
│   ├── styles.css                 # Dark telemetry theme & responsive grid
│   └── app.js                     # API wiring, state management, Canvas charts
├── data/
│   └── zone_telemetry.csv         # Pre-generated 30-day multi-zone hourly seed dataset (3,600 rows)
├── docs/
│   └── ARCHITECTURE.md            # Pipeline and system architecture documentation
├── tests/
│   ├── conftest.py                # Isolated tmp_path SQLite DB fixture & TestClient
│   ├── test_etl_and_ml.py         # Unit & ML tests (ETL, burst/night leaks, normal false-positive guard, forecast bounds)
│   └── test_api_and_workflows.py  # API integration, CSV upload, work-order state machine & negative tests
├── deploy/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── render.yaml
│   └── .env.example
├── requirements.txt
├── .gitignore
└── README.md
```

## Prerequisites & Setup

1. **Create/activate a Python 3.11+ virtual environment** and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Optional environment configuration**:
   Copy `deploy/.env.example` to `.env` if you want to override the default SQLite path.

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | `sqlite:///./data/water_intelligence.db` | SQLAlchemy database connection URL. |

## Verified Run & Test Commands

### Run the Web Application
From the project root directory:
```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000/` in your browser (interactive API docs available at `http://127.0.0.1:8000/docs`).

### Run the Automated Test Suite
Verified command from the project root directory:
```bash
python -m pytest tests -v
```
**Verified test result**: **14 passed, 0 failed** (`tests/test_api_and_workflows.py` and `tests/test_etl_and_ml.py` — covering ETL cleaning/validation, normal-usage false-positive prevention, synthetic pipe burst detection, synthetic night-flow leak detection, Ridge & RandomForest forecast MAPE bounds, JSON/CSV ingestion, work-order lifecycle transitions, and 400/404 error handling).

## API Endpoints Summary

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check and DB record counts |
| `GET` | `/api/kpis` | Executive network KPIs (at-risk zones, water loss, active WOs, next-day demand) |
| `GET` | `/api/zones` | Zone Risk Status summary table |
| `GET` | `/api/zones/{zone_id}/telemetry` | Cleaned hourly telemetry & diurnal baselines |
| `POST` | `/api/telemetry/ingest` | Ingest JSON telemetry batch with ETL cleaning and optional scan |
| `POST` | `/api/telemetry/upload-csv` | Upload CSV telemetry file with ETL cleaning and optional scan |
| `POST` | `/api/anomalies/scan` | Trigger IsolationForest + Z-score anomaly scan |
| `GET` | `/api/anomalies` | List detected leak/burst anomaly alerts |
| `GET` | `/api/work-orders` | List inspection work orders |
| `POST` | `/api/work-orders` | Create an inspection work order |
| `PATCH` | `/api/work-orders/{order_id}/status` | Transition work order (`open` → `dispatched` → `repaired`) |
| `GET` | `/api/forecasts` | Next-day demand forecasts across all zones |
| `GET` | `/api/forecasts/{zone_id}` | Detailed forecast + Ridge vs. RandomForest metrics + 14-day history |
| `POST` | `/api/forecasts/run` | Re-run and persist demand forecasts |

## Deployment (`deploy/`)

- `deploy/Dockerfile` and `deploy/docker-compose.yml` are provided for containerized deployment. *(Note: Docker container builds were not executed locally because a Docker daemon is not installed on the local Windows host.)*
- `deploy/render.yaml` provides a ready-to-use Render web service blueprint.

## Limitations & Future Improvements

- **Synthetic Telemetry**: The seed dataset (`data/zone_telemetry.csv`) is synthetically generated rather than sourced from a live municipal SCADA historian, though the ingestion API accepts live JSON and CSV feeds with the same schema.
- **SQLite Concurrency**: SQLite is ideal for single-node demos and local deployments; high-throughput multi-worker production deployments should point `DATABASE_URL` to PostgreSQL/TimescaleDB.
- **Weather Forecast Integration**: Next-day forecasting currently projects ambient temperature from recent observations rather than integrating an external meteorological forecast API.

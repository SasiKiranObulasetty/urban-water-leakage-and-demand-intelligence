"""Integration, workflow, negative, and edge-case tests for FastAPI backend."""

from __future__ import annotations

import pandas as pd


def test_health_and_frontend_served(client) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["zones_count"] == 5
    assert body["telemetry_records"] >= 3500

    root = client.get("/")
    assert root.status_code == 200
    assert "Urban Water Leakage" in root.text


def test_kpis_and_zone_risk_status_reflect_demo_leaks(client) -> None:
    kpi_res = client.get("/api/kpis")
    assert kpi_res.status_code == 200
    kpis = kpi_res.json()
    assert kpis["total_zones"] == 5
    assert kpis["at_risk_zones"] >= 2
    assert kpis["estimated_water_loss_m3_day"] > 0.0
    assert kpis["next_day_network_demand_m3"] > 0.0

    zones_res = client.get("/api/zones")
    assert zones_res.status_code == 200
    zones = {z["zone_id"]: z for z in zones_res.json()["zones"]}
    assert zones["DMA-03"]["risk_status"] in {"high", "critical"}
    assert zones["DMA-02"]["risk_status"] in {"medium", "high", "critical"}
    assert zones["DMA-01"]["risk_status"] == "normal"
    assert zones["DMA-04"]["risk_status"] == "normal"


def test_zone_telemetry_endpoint_and_404(client) -> None:
    res = client.get("/api/zones/DMA-01/telemetry?hours=24")
    assert res.status_code == 200
    data = res.json()
    assert data["zone_id"] == "DMA-01"
    assert len(data["records"]) == 24

    missing = client.get("/api/zones/DMA-99/telemetry")
    assert missing.status_code == 404


def test_telemetry_ingest_burst_flags_normal_zone(client) -> None:
    # Inject a 12h burst into previously normal DMA-01
    timestamps = pd.date_range("2026-12-15T00:00:00", periods=12, freq="h")
    records = [
        {
            "zone_id": "DMA-01",
            "timestamp": ts.isoformat(),
            "flow_m3h": 275.0,
            "pressure_bar": 2.65,
            "temperature_c": 18.0,
            "is_holiday": 0,
        }
        for ts in timestamps
    ]
    res = client.post("/api/telemetry/ingest", json={"records": records, "run_anomaly_scan": True})
    assert res.status_code == 201
    payload = res.json()
    assert payload["ingestion"]["inserted"] == 12
    assert payload["anomaly_scan"][0]["zone_id"] == "DMA-01"
    assert payload["anomaly_scan"][0]["is_anomaly"] is True

    anom_res = client.get("/api/anomalies?zone_id=DMA-01")
    assert anom_res.status_code == 200
    assert len(anom_res.json()["anomalies"]) >= 1


def test_csv_upload_and_invalid_upload_rejected(client) -> None:
    csv_content = (
        "zone_id,timestamp,flow_m3h,pressure_bar,temperature_c,is_holiday\n"
        "DMA-04,2026-12-15T00:00:00,29.5,4.45,17.0,0\n"
        "DMA-04,2026-12-15T01:00:00,28.1,4.48,16.8,0\n"
    )
    ok_res = client.post(
        "/api/telemetry/upload-csv?run_anomaly_scan=false",
        files={"file": ("batch.csv", csv_content.encode("utf-8"), "text/csv")},
    )
    assert ok_res.status_code == 201
    assert ok_res.json()["ingestion"]["inserted"] == 2

    bad_ext = client.post(
        "/api/telemetry/upload-csv",
        files={"file": ("batch.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    empty_csv = client.post(
        "/api/telemetry/upload-csv",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_csv.status_code == 400


def test_work_order_workflow_open_dispatched_repaired_and_invalid_transitions(client) -> None:
    # Create a new work order linked to an active anomaly
    anoms = client.get("/api/anomalies?status=active").json()["anomalies"]
    target_anom = anoms[0]

    create_res = client.post(
        "/api/work-orders",
        json={
            "zone_id": target_anom["zone_id"],
            "anomaly_id": target_anom["id"],
            "title": "Emergency Valve & Acoustic Check",
            "description": "Verify burst segment isolation",
            "priority": "critical",
            "assigned_crew": "Crew-Delta",
        },
    )
    assert create_res.status_code == 201
    wo = create_res.json()["work_order"]
    assert wo["status"] == "open"
    assert wo["dispatched_at"] is None
    wo_id = wo["id"]

    # Transition open -> dispatched
    disp_res = client.patch(
        f"/api/work-orders/{wo_id}/status",
        json={"status": "dispatched", "assigned_crew": "Crew-Delta-Lead"},
    )
    assert disp_res.status_code == 200
    disp_wo = disp_res.json()["work_order"]
    assert disp_wo["status"] == "dispatched"
    assert disp_wo["dispatched_at"] is not None
    assert disp_wo["assigned_crew"] == "Crew-Delta-Lead"

    # Transition dispatched -> repaired
    rep_res = client.patch(
        f"/api/work-orders/{wo_id}/status",
        json={"status": "repaired", "resolution_notes": "Replaced fractured 300mm main joint."},
    )
    assert rep_res.status_code == 200
    rep_wo = rep_res.json()["work_order"]
    assert rep_wo["status"] == "repaired"
    assert rep_wo["repaired_at"] is not None

    # Linked anomaly should now be marked resolved
    updated_anoms = client.get(f"/api/anomalies?zone_id={target_anom['zone_id']}").json()["anomalies"]
    linked = [a for a in updated_anoms if a["id"] == target_anom["id"]][0]
    assert linked["status"] == "resolved"

    # Negative: repaired -> open must be rejected with 400
    invalid_res = client.patch(f"/api/work-orders/{wo_id}/status", json={"status": "open"})
    assert invalid_res.status_code == 400

    # Negative: missing work order returns 404
    missing_wo = client.patch("/api/work-orders/99999/status", json={"status": "dispatched"})
    assert missing_wo.status_code == 404

    # Negative: creating work order for unknown zone returns 404
    unknown_zone = client.post(
        "/api/work-orders",
        json={"zone_id": "NO-SUCH-DMA", "title": "Invalid Zone Check"},
    )
    assert unknown_zone.status_code == 404


def test_demand_forecast_endpoints_and_404(client) -> None:
    list_res = client.get("/api/forecasts")
    assert list_res.status_code == 200
    forecasts = list_res.json()["forecasts"]
    assert len(forecasts) == 5

    zone_res = client.get("/api/forecasts/DMA-01?model_type=ridge")
    assert zone_res.status_code == 200
    fc = zone_res.json()["forecast"]
    assert fc["zone_id"] == "DMA-01"
    assert fc["model_used"] == "Ridge"
    assert fc["val_mape_pct"] < 12.0

    run_res = client.post("/api/forecasts/run", json={"model_type": "random_forest", "zone_id": "DMA-04"})
    assert run_res.status_code == 200
    assert run_res.json()["forecasts"][0]["model_used"] == "RandomForest"

    missing_res = client.get("/api/forecasts/UNKNOWN-99")
    assert missing_res.status_code == 404

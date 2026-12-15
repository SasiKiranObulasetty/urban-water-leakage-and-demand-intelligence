const state = {
  zones: [],
  anomalies: [],
  workOrders: [],
  selectedZoneId: null,
  selectedModel: "auto",
};

const $ = (id) => document.getElementById(id);

function showToast(message, isError = false) {
  const banner = $("toast-banner");
  banner.textContent = message;
  banner.classList.remove("hidden", "error");
  if (isError) banner.classList.add("error");
  clearTimeout(banner._timer);
  banner._timer = setTimeout(() => banner.classList.add("hidden"), 4500);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : null;
  if (!res.ok) {
    const detail = data?.detail || `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

function severityColor(sev) {
  switch (sev) {
    case "critical": return "#ef4444";
    case "high": return "#f97316";
    case "medium": return "#f59e0b";
    case "low": return "#3b82f6";
    default: return "#22c55e";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function loadHealth() {
  const pill = $("health-pill");
  try {
    const data = await apiFetch("/health");
    pill.textContent = `Online · ${data.zones_count} DMAs · ${data.telemetry_records.toLocaleString()} pts`;
    pill.classList.remove("error");
  } catch (err) {
    pill.textContent = "Backend Offline";
    pill.classList.add("error");
  }
}

async function loadKpis() {
  const data = await apiFetch("/api/kpis");
  $("kpi-at-risk").textContent = `${data.at_risk_zones} / ${data.total_zones}`;
  $("kpi-critical-sub").textContent = `${data.critical_zones} critical · ${data.active_anomalies} active alerts`;
  $("kpi-loss").textContent = `${Number(data.estimated_water_loss_m3_day).toLocaleString()} m³/d`;
  $("kpi-orders").textContent = `${data.open_work_orders + data.dispatched_work_orders}`;
  $("kpi-orders-sub").textContent = `${data.open_work_orders} open · ${data.dispatched_work_orders} dispatched · ${data.repaired_work_orders} repaired`;
  $("kpi-demand").textContent = `${Number(data.next_day_network_demand_m3).toLocaleString()} m³`;
  $("kpi-pressure").textContent = `${data.avg_network_pressure_bar} bar`;
}

function populateZoneSelects() {
  const ids = ["wo-zone-select", "forecast-zone-select", "ing-zone-id"];
  for (const id of ids) {
    const el = $(id);
    if (!el) continue;
    const prev = el.value;
    el.innerHTML = state.zones
      .map((z) => `<option value="${escapeHtml(z.zone_id)}">${escapeHtml(z.zone_id)} — ${escapeHtml(z.zone_name)}</option>`)
      .join("");
    if (prev && state.zones.some((z) => z.zone_id === prev)) {
      el.value = prev;
    } else if (state.selectedZoneId) {
      el.value = state.selectedZoneId;
    }
  }
}

function renderZonesTable() {
  const tbody = $("zones-tbody");
  const filter = $("zone-risk-filter").value;

  const filtered = state.zones.filter((z) => {
    if (filter === "critical") return z.risk_status === "critical";
    if (filter === "high") return z.risk_status === "critical" || z.risk_status === "high";
    if (filter === "at_risk") return z.risk_status !== "normal";
    if (filter === "normal") return z.risk_status === "normal";
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No zones match the selected filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((z) => {
      const pct = Math.min(100, Math.round(z.risk_score * 100));
      const color = severityColor(z.risk_status);
      const selectedClass = z.zone_id === state.selectedZoneId ? "selected-row" : "";
      const dropStr = z.pressure_drop_bar > 0 ? `(-${z.pressure_drop_bar.toFixed(2)} bar)` : `(+${Math.abs(z.pressure_drop_bar).toFixed(2)})`;
      return `
        <tr class="${selectedClass}" data-zone-id="${escapeHtml(z.zone_id)}">
          <td>
            <strong>${escapeHtml(z.zone_id)}</strong><br/>
            <span class="item-meta">${escapeHtml(z.zone_name)}</span>
          </td>
          <td>${escapeHtml(z.zone_type)}</td>
          <td>${Number(z.latest_flow_m3h).toFixed(1)} m³/h</td>
          <td>${Number(z.latest_pressure_bar).toFixed(2)} bar <span class="item-meta">${dropStr}</span></td>
          <td>${Number(z.night_to_day_ratio).toFixed(3)}</td>
          <td>${Number(z.estimated_loss_m3_day).toFixed(1)} m³/d</td>
          <td>
            <div class="risk-bar-wrap">
              <div class="risk-bar"><div class="risk-fill" style="width:${pct}%;background:${color};"></div></div>
              <span>${pct}%</span>
            </div>
          </td>
          <td><span class="badge badge-${escapeHtml(z.risk_status)}">${escapeHtml(z.risk_status)}</span></td>
          <td>
            <button class="btn btn-secondary btn-sm btn-dispatch-zone" data-zone="${escapeHtml(z.zone_id)}" type="button">
              Inspect / WO
            </button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-zone-id]").forEach((row) => {
    row.addEventListener("click", (e) => {
      const zid = row.getAttribute("data-zone-id");
      if (e.target.closest(".btn-dispatch-zone")) {
        openWorkOrderFormForZone(zid);
        return;
      }
      selectZone(zid);
    });
  });
}

async function loadZones() {
  const data = await apiFetch("/api/zones");
  state.zones = data.zones || [];
  if (!state.selectedZoneId && state.zones.length > 0) {
    state.selectedZoneId = state.zones[0].zone_id;
  }
  populateZoneSelects();
  renderZonesTable();
}

function openWorkOrderFormForZone(zoneId, anomaly = null) {
  $("new-wo-form").classList.remove("hidden");
  $("wo-zone-select").value = zoneId;
  if (anomaly) {
    $("wo-anomaly-id-input").value = anomaly.id;
    $("wo-priority-select").value = anomaly.severity === "critical" ? "critical" : "high";
    $("wo-title-input").value = `Leak Investigation — ${zoneId} (${anomaly.severity.toUpperCase()})`;
    $("wo-desc-input").value = anomaly.probable_cause;
  } else {
    $("wo-anomaly-id-input").value = "";
    $("wo-title-input").value = `Hydraulic Inspection — ${zoneId}`;
    $("wo-desc-input").value = "";
  }
}

function renderWorkOrders() {
  const list = $("work-orders-list");
  const filter = $("wo-status-filter").value;
  const filtered = state.workOrders.filter((w) => filter === "all" || w.status === filter);
  $("wo-count-badge").textContent = state.workOrders.length;

  if (filtered.length === 0) {
    list.innerHTML = `<div class="item-card"><span class="item-meta">No work orders for this status filter.</span></div>`;
    return;
  }

  list.innerHTML = filtered
    .map((wo) => {
      const actions = [];
      if (wo.status === "open") {
        actions.push(`<button class="btn btn-primary btn-sm" data-wo-action="dispatched" data-wo-id="${wo.id}" type="button">Dispatch Crew</button>`);
      }
      if (wo.status === "open" || wo.status === "dispatched") {
        actions.push(`<button class="btn btn-secondary btn-sm" data-wo-action="repaired" data-wo-id="${wo.id}" type="button">Mark Repaired</button>`);
      }
      return `
        <div class="item-card">
          <div class="item-card-top">
            <span class="item-title">#${wo.id} · ${escapeHtml(wo.title)}</span>
            <div>
              <span class="badge badge-${escapeHtml(wo.priority)}">${escapeHtml(wo.priority)}</span>
              <span class="badge badge-${escapeHtml(wo.status)}">${escapeHtml(wo.status)}</span>
            </div>
          </div>
          <div class="item-meta">Zone: <strong>${escapeHtml(wo.zone_id)}</strong> · Crew: ${escapeHtml(wo.assigned_crew)} · Created ${new Date(wo.created_at).toLocaleString()}</div>
          ${wo.description ? `<div class="item-meta">${escapeHtml(wo.description)}</div>` : ""}
          ${wo.resolution_notes ? `<div class="item-meta">Resolution: ${escapeHtml(wo.resolution_notes)}</div>` : ""}
          ${actions.length ? `<div class="item-actions">${actions.join("")}</div>` : ""}
        </div>
      `;
    })
    .join("");

  list.querySelectorAll("button[data-wo-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-wo-id");
      const nextStatus = btn.getAttribute("data-wo-action");
      const notes = nextStatus === "repaired" ? "Valve isolation & main repair verified." : undefined;
      try {
        await apiFetch(`/api/work-orders/${id}/status`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: nextStatus, resolution_notes: notes }),
        });
        showToast(`Work order #${id} transitioned to ${nextStatus}.`);
        await refreshAll();
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });
}

function renderAnomalies() {
  const list = $("anomalies-list");
  const active = state.anomalies.filter((a) => a.status === "active");
  $("anom-count-badge").textContent = active.length;

  if (state.anomalies.length === 0) {
    list.innerHTML = `<div class="item-card"><span class="item-meta">No hydraulic anomalies detected.</span></div>`;
    return;
  }

  list.innerHTML = state.anomalies
    .map((a) => {
      return `
        <div class="item-card">
          <div class="item-card-top">
            <span class="item-title">${escapeHtml(a.zone_id)} · ${escapeHtml(a.probable_cause)}</span>
            <div>
              <span class="badge badge-${escapeHtml(a.severity)}">${escapeHtml(a.severity)}</span>
              <span class="badge badge-${a.status === "resolved" ? "repaired" : "open"}">${escapeHtml(a.status)}</span>
            </div>
          </div>
          <div class="item-meta">Score: ${(a.anomaly_score * 100).toFixed(0)}% · Max Z: ${a.z_score} · Pressure Drop: ${a.pressure_drop_bar} bar · Est. Loss: ${a.estimated_loss_m3_day} m³/d</div>
          <div class="item-meta">${escapeHtml(a.evidence_summary)}</div>
          <div class="item-actions">
            <button class="btn btn-secondary btn-sm btn-wo-from-anom" data-anom-id="${a.id}" type="button">Create Work Order</button>
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".btn-wo-from-anom").forEach((btn) => {
    btn.addEventListener("click", () => {
      const aid = Number(btn.getAttribute("data-anom-id"));
      const anom = state.anomalies.find((x) => x.id === aid);
      if (anom) openWorkOrderFormForZone(anom.zone_id, anom);
    });
  });
}

async function loadWorkOrdersAndAnomalies() {
  const [woData, anomData] = await Promise.all([
    apiFetch("/api/work-orders"),
    apiFetch("/api/anomalies"),
  ]);
  state.workOrders = woData.work_orders || [];
  state.anomalies = anomData.anomalies || [];
  renderWorkOrders();
  renderAnomalies();
}

function drawLineChart(canvas, labels, seriesList, forecastPoint = null) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { top: 16, right: 20, bottom: 28, left: 52 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allVals = seriesList.flatMap((s) => s.values);
  if (forecastPoint) {
    allVals.push(forecastPoint.upper, forecastPoint.lower, forecastPoint.value);
  }
  if (allVals.length === 0) return;

  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const span = Math.max(1e-3, rawMax - rawMin);
  const yMin = Math.max(0, rawMin - span * 0.12);
  const yMax = rawMax + span * 0.12;

  const totalSteps = labels.length + (forecastPoint ? 1 : 0);
  const xFor = (i) => pad.left + (totalSteps <= 1 ? plotW / 2 : (i / (totalSteps - 1)) * plotW);
  const yFor = (v) => pad.top + plotH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  // Grid lines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.15)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#93a7c4";
  ctx.font = "11px sans-serif";
  for (let g = 0; g <= 4; g++) {
    const val = yMin + ((yMax - yMin) * g) / 4;
    const y = yFor(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(val >= 100 ? Math.round(val).toString() : val.toFixed(1), 6, y + 4);
  }

  // X-axis sparse labels
  const step = Math.max(1, Math.floor(totalSteps / 6));
  for (let i = 0; i < labels.length; i += step) {
    ctx.fillText(labels[i], xFor(i) - 16, h - 8);
  }
  if (forecastPoint) {
    ctx.fillStyle = "#fcd34d";
    ctx.fillText(forecastPoint.label, xFor(labels.length) - 18, h - 8);
  }

  // Lines
  for (const s of seriesList) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    ctx.setLineDash(s.dashed ? [5, 4] : []);
    ctx.beginPath();
    s.values.forEach((v, idx) => {
      const x = xFor(idx);
      const y = yFor(v);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Forecast point + confidence interval
  if (forecastPoint && labels.length > 0) {
    const fx = xFor(labels.length);
    const fy = yFor(forecastPoint.value);
    const prevX = xFor(labels.length - 1);
    const prevY = yFor(seriesList[1]?.values.at(-1) ?? seriesList[0].values.at(-1));

    ctx.strokeStyle = "rgba(245, 158, 11, 0.5)";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(fx, yFor(forecastPoint.upper));
    ctx.lineTo(fx, yFor(forecastPoint.lower));
    ctx.stroke();

    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(prevX, prevY);
    ctx.lineTo(fx, fy);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(fx, fy, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function loadForecastAndTelemetryForZone(zoneId) {
  if (!zoneId) return;
  const [fcRes, telRes] = await Promise.all([
    apiFetch(`/api/forecasts/${encodeURIComponent(zoneId)}?model_type=${encodeURIComponent(state.selectedModel)}`),
    apiFetch(`/api/zones/${encodeURIComponent(zoneId)}/telemetry?hours=48`),
  ]);

  const fc = fcRes.forecast;
  $("fc-predicted").textContent = `${Number(fc.predicted_demand_m3).toLocaleString()} m³`;
  $("fc-date").textContent = `Target: ${fc.forecast_date}`;
  $("fc-interval").textContent = `${Math.round(fc.lower_bound_m3)} – ${Math.round(fc.upper_bound_m3)} m³`;
  $("fc-model-used").textContent = `Selected: ${fc.model_used}`;
  $("fc-mae").textContent = `${fc.val_mae_m3} m³ MAE`;
  $("fc-mape").textContent = `MAPE: ${fc.val_mape_pct}% · R²: ${fc.r2_score}`;
  $("fc-ridge-mae").textContent = `Ridge MAE: ${fc.ridge_val_mae_m3}`;
  $("fc-rf-mae").textContent = `RF MAE: ${fc.rf_val_mae_m3}`;

  const hist = fc.history || [];
  drawLineChart(
    $("forecast-chart"),
    hist.map((h) => h.date.slice(5)),
    [
      { color: "#38bdf8", values: hist.map((h) => h.actual_demand_m3), width: 2.2 },
      { color: "#f59e0b", values: hist.map((h) => h.predicted_demand_m3), width: 1.8, dashed: true },
    ],
    {
      label: fc.forecast_date.slice(5),
      value: fc.predicted_demand_m3,
      lower: fc.lower_bound_m3,
      upper: fc.upper_bound_m3,
    }
  );

  const recs = telRes.records || [];
  drawLineChart(
    $("telemetry-chart"),
    recs.map((r) => r.timestamp.slice(11, 16)),
    [
      { color: "#38bdf8", values: recs.map((r) => r.flow_m3h), width: 2.2 },
      { color: "#94a3b8", values: recs.map((r) => r.hour_flow_med), width: 1.6, dashed: true },
    ]
  );
}

async function selectZone(zoneId) {
  state.selectedZoneId = zoneId;
  $("forecast-zone-select").value = zoneId;
  renderZonesTable();
  await loadForecastAndTelemetryForZone(zoneId);
}

async function refreshAll() {
  await Promise.all([loadHealth(), loadZones(), loadWorkOrdersAndAnomalies()]);
  await loadKpis();
  if (state.selectedZoneId) {
    await loadForecastAndTelemetryForZone(state.selectedZoneId);
  }
}

function wireEvents() {
  $("zone-risk-filter").addEventListener("change", renderZonesTable);
  $("wo-status-filter").addEventListener("change", renderWorkOrders);

  $("forecast-zone-select").addEventListener("change", (e) => selectZone(e.target.value));
  $("forecast-model-select").addEventListener("change", (e) => {
    state.selectedModel = e.target.value;
    loadForecastAndTelemetryForZone(state.selectedZoneId);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.getAttribute("data-tab")}`).classList.add("active");
    });
  });

  $("btn-new-wo-toggle").addEventListener("click", () => {
    $("new-wo-form").classList.toggle("hidden");
  });
  $("btn-wo-cancel").addEventListener("click", () => {
    $("new-wo-form").classList.add("hidden");
  });

  $("new-wo-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const anomIdRaw = $("wo-anomaly-id-input").value;
    try {
      await apiFetch("/api/work-orders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          zone_id: $("wo-zone-select").value,
          anomaly_id: anomIdRaw ? Number(anomIdRaw) : null,
          title: $("wo-title-input").value,
          description: $("wo-desc-input").value,
          priority: $("wo-priority-select").value,
          assigned_crew: $("wo-crew-input").value,
        }),
      });
      $("new-wo-form").reset();
      $("new-wo-form").classList.add("hidden");
      showToast("Inspection work order created.");
      await refreshAll();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-run-scan").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/anomalies/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window_hours: 48 }),
      });
      showToast(`Anomaly scan complete: ${res.anomalies_detected} leak zones flagged across ${res.scanned_zones} DMAs.`);
      await refreshAll();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-run-forecast").addEventListener("click", async () => {
    try {
      await apiFetch("/api/forecasts/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_type: state.selectedModel }),
      });
      showToast("Demand forecasts refreshed.");
      await refreshAll();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Ingestion modal
  $("btn-ingest-open").addEventListener("click", () => {
    const nowIso = new Date().toISOString().slice(0, 19);
    $("ing-timestamp").value = nowIso;
    $("ingest-modal").classList.remove("hidden");
  });
  $("btn-ingest-close").addEventListener("click", () => $("ingest-modal").classList.add("hidden"));
  $("btn-preset-burst").addEventListener("click", () => {
    $("ing-flow").value = "310.0";
    $("ing-pressure").value = "2.55";
  });

  $("ingest-json-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/telemetry/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_anomaly_scan: true,
          records: [
            {
              zone_id: $("ing-zone-id").value,
              timestamp: $("ing-timestamp").value,
              flow_m3h: Number($("ing-flow").value),
              pressure_bar: Number($("ing-pressure").value),
              temperature_c: Number($("ing-temp").value),
              is_holiday: 0,
            },
          ],
        }),
      });
      $("ingest-modal").classList.add("hidden");
      showToast("Telemetry ingested and anomaly scan updated.");
      await refreshAll();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("ingest-csv-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = $("ing-csv-file");
    if (!fileInput.files.length) return;
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    try {
      const res = await apiFetch("/api/telemetry/upload-csv?run_anomaly_scan=true", {
        method: "POST",
        body: formData,
      });
      $("ingest-modal").classList.add("hidden");
      showToast(`CSV ingested: ${res.ingestion.records_cleaned} cleaned rows.`);
      await refreshAll();
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  wireEvents();
  try {
    await refreshAll();
  } catch (err) {
    showToast(`Failed to initialize dashboard: ${err.message}`, true);
  }
});

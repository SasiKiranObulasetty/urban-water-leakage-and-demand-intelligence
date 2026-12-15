"""ETL cleaner and hydraulic feature engineering for multi-zone water telemetry."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_TELEMETRY_COLUMNS = {"zone_id", "timestamp", "flow_m3h", "pressure_bar"}


def clean_telemetry(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate, deduplicate, bound-check, and impute hourly telemetry records."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Telemetry dataset is empty.")

    missing_cols = REQUIRED_TELEMETRY_COLUMNS - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required telemetry columns: {sorted(missing_cols)}")

    df = raw_df.copy()
    df["zone_id"] = df["zone_id"].astype(str).str.strip().str.upper()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    df = df.dropna(subset=["zone_id", "timestamp"]).copy()
    # Normalize timezone-aware timestamps to naive UTC-like timestamps
    if getattr(df["timestamp"].dt, "tz", None) is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert(None)

    df["flow_m3h"] = pd.to_numeric(df["flow_m3h"], errors="coerce")
    df["pressure_bar"] = pd.to_numeric(df["pressure_bar"], errors="coerce")

    if "temperature_c" not in df.columns:
        df["temperature_c"] = 18.0
    else:
        df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce").fillna(18.0)

    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0
    else:
        df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="coerce").fillna(0).astype(int).clip(0, 1)

    if "zone_name" not in df.columns:
        df["zone_name"] = df["zone_id"]
    else:
        df["zone_name"] = df["zone_name"].fillna(df["zone_id"]).astype(str)

    if "zone_type" not in df.columns:
        df["zone_type"] = "mixed"
    else:
        df["zone_type"] = df["zone_type"].fillna("mixed").astype(str)

    # Sort and deduplicate keeping latest observation per (zone_id, timestamp)
    df = df.sort_values(["zone_id", "timestamp"]).drop_duplicates(
        subset=["zone_id", "timestamp"], keep="last"
    )

    # Physical bounds check: flow must be >= 0 and <= 5000, pressure in (0.1, 15.0]
    df.loc[(df["flow_m3h"] < 0.0) | (df["flow_m3h"] > 5000.0), "flow_m3h"] = np.nan
    df.loc[(df["pressure_bar"] <= 0.1) | (df["pressure_bar"] > 15.0), "pressure_bar"] = np.nan

    # Per-zone temporal interpolation + forward/backward fill
    cleaned_groups: list[pd.DataFrame] = []
    for _, group in df.groupby("zone_id", sort=True):
        g = group.sort_values("timestamp").copy()
        for col in ("flow_m3h", "pressure_bar", "temperature_c"):
            g[col] = g[col].interpolate(method="linear", limit_direction="both").ffill().bfill()
        # Fallback if an entire zone had NaNs
        g["flow_m3h"] = g["flow_m3h"].fillna(50.0).clip(lower=0.0)
        g["pressure_bar"] = g["pressure_bar"].fillna(4.0).clip(lower=0.2)
        cleaned_groups.append(g)

    result = pd.concat(cleaned_groups, ignore_index=True)
    result = result.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
    return result


def build_hourly_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling baselines, diurnal Z-scores, and hydraulic pressure drop features."""
    if cleaned_df.empty:
        return cleaned_df.copy()

    df = cleaned_df.sort_values(["zone_id", "timestamp"]).copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = df["hour"].between(0, 4).astype(int)
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    feature_frames: list[pd.DataFrame] = []
    for _, group in df.groupby("zone_id", sort=True):
        g = group.sort_values("timestamp").copy()

        # Lagged rolling 7-day (168h) baseline shifted by 24h to avoid burst self-masking
        shifted_flow = g["flow_m3h"].shift(24)
        shifted_pressure = g["pressure_bar"].shift(24)

        g["flow_baseline_7d"] = (
            shifted_flow.rolling(window=168, min_periods=12).median()
        )
        g["flow_baseline_7d"] = g["flow_baseline_7d"].fillna(
            g["flow_m3h"].expanding(min_periods=1).median()
        )

        g["pressure_baseline_7d"] = (
            shifted_pressure.rolling(window=168, min_periods=12).median()
        )
        g["pressure_baseline_7d"] = g["pressure_baseline_7d"].fillna(
            g["pressure_bar"].expanding(min_periods=1).median()
        )

        # Rolling 24h stats and Z-score against shifted 7-day rolling distribution
        rolling_mean = shifted_flow.rolling(window=168, min_periods=12).mean()
        rolling_std = shifted_flow.rolling(window=168, min_periods=12).std()
        rolling_mean = rolling_mean.fillna(g["flow_m3h"].mean())
        rolling_std = rolling_std.fillna(max(float(g["flow_m3h"].std()), 2.0)).clip(lower=2.0)

        g["flow_rolling_mean_24h"] = g["flow_m3h"].rolling(window=24, min_periods=1).mean()
        g["flow_rolling_std_24h"] = g["flow_m3h"].rolling(window=24, min_periods=1).std().fillna(0.0)
        g["rolling_zscore"] = (g["flow_m3h"] - rolling_mean) / rolling_std

        # Hour-of-day diurnal baseline using historical (pre-last-72h when available) observations
        n_rows = len(g)
        ref_cutoff = max(24, n_rows - 72) if n_rows > 96 else n_rows
        ref_slice = g.iloc[:ref_cutoff]

        hourly_stats = (
            ref_slice.groupby("hour")
            .agg(
                hour_flow_med=("flow_m3h", "median"),
                hour_flow_std=("flow_m3h", "std"),
                hour_pressure_med=("pressure_bar", "median"),
                hour_pressure_std=("pressure_bar", "std"),
            )
            .reset_index()
        )
        hourly_stats["hour_flow_std"] = hourly_stats["hour_flow_std"].fillna(4.0).clip(lower=3.0)
        hourly_stats["hour_pressure_std"] = hourly_stats["hour_pressure_std"].fillna(0.08).clip(lower=0.06)

        g = g.merge(hourly_stats, on="hour", how="left")
        g["diurnal_flow_ratio"] = g["flow_m3h"] / g["hour_flow_med"].clip(lower=1.0)
        g["diurnal_flow_excess"] = g["flow_m3h"] - g["hour_flow_med"]
        g["diurnal_zscore"] = g["diurnal_flow_excess"] / g["hour_flow_std"]

        # Positive pressure_drop_bar means observed pressure fell below expected diurnal pressure
        g["pressure_drop_bar"] = g["hour_pressure_med"] - g["pressure_bar"]
        g["pressure_zscore"] = (g["hour_pressure_med"] - g["pressure_bar"]) / g["hour_pressure_std"]

        feature_frames.append(g)

    featured = pd.concat(feature_frames, ignore_index=True)
    return featured.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)


def build_daily_zone_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly features to daily zone records with night-to-day ratios and forecast lags."""
    if hourly_df.empty:
        return pd.DataFrame()

    df = hourly_df.copy()
    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour
    if "date" not in df.columns:
        df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    records: list[dict] = []
    for (zone_id, date_str), grp in df.groupby(["zone_id", "date"], sort=True):
        night_grp = grp[grp["hour"].between(0, 4)]
        day_grp = grp[grp["hour"].between(6, 21)]

        min_night_flow = float(night_grp["flow_m3h"].mean()) if not night_grp.empty else float(grp["flow_m3h"].min())
        avg_day_flow = float(day_grp["flow_m3h"].mean()) if not day_grp.empty else float(grp["flow_m3h"].mean())
        night_to_day_ratio = min_night_flow / max(avg_day_flow, 1.0)

        pressure_drop = float(grp["pressure_drop_bar"].mean()) if "pressure_drop_bar" in grp.columns else 0.0
        max_pressure_drop = float(grp["pressure_drop_bar"].max()) if "pressure_drop_bar" in grp.columns else 0.0

        ts_date = pd.Timestamp(date_str)
        records.append(
            {
                "zone_id": zone_id,
                "date": date_str,
                "date_dt": ts_date,
                "total_demand_m3": round(float(grp["flow_m3h"].sum()), 3),
                "avg_flow_m3h": round(float(grp["flow_m3h"].mean()), 3),
                "peak_flow_m3h": round(float(grp["flow_m3h"].max()), 3),
                "min_night_flow_m3h": round(min_night_flow, 3),
                "avg_day_flow_m3h": round(avg_day_flow, 3),
                "night_to_day_ratio": round(night_to_day_ratio, 4),
                "avg_pressure_bar": round(float(grp["pressure_bar"].mean()), 3),
                "min_pressure_bar": round(float(grp["pressure_bar"].min()), 3),
                "pressure_drop_bar": round(pressure_drop, 4),
                "max_pressure_drop_bar": round(max_pressure_drop, 4),
                "avg_temperature_c": round(float(grp["temperature_c"].mean()), 2),
                "is_weekend": int(ts_date.day_of_week >= 5),
                "day_of_week": int(ts_date.day_of_week),
                "is_holiday": int(grp["is_holiday"].max()),
                "hours_count": int(len(grp)),
            }
        )

    daily = pd.DataFrame(records).sort_values(["zone_id", "date_dt"]).reset_index(drop=True)

    # Add lagged demand features per zone for forecasting
    lag_frames: list[pd.DataFrame] = []
    for _, grp in daily.groupby("zone_id", sort=True):
        g = grp.sort_values("date_dt").copy()
        g["lag_1d_demand"] = g["total_demand_m3"].shift(1)
        g["lag_2d_demand"] = g["total_demand_m3"].shift(2)
        g["lag_7d_demand"] = g["total_demand_m3"].shift(7)
        g["rolling_7d_demand_mean"] = g["total_demand_m3"].shift(1).rolling(7, min_periods=1).mean()
        g["rolling_7d_demand_std"] = g["total_demand_m3"].shift(1).rolling(7, min_periods=1).std().fillna(0.0)
        lag_frames.append(g)

    return pd.concat(lag_frames, ignore_index=True).sort_values(["zone_id", "date_dt"]).reset_index(drop=True)

"""Demand forecasting module for MediSentinel AI.

Calculates historical daily consumption averages, recent consumption trends,
and explainable short-term demand forecasts using Pandas and NumPy.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DB_PATH,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WEIGHT,
    FORECAST_RECENT_WINDOW_DAYS,
    FORECAST_TREND_THRESHOLD_PCT,
)
from src.db import fetch_table_df


def _classify_trend(
    avg_daily: float,
    recent_avg: float,
    trend_pct: float,
    threshold_pct: float = FORECAST_TREND_THRESHOLD_PCT,
) -> str:
    """Classify demand trend direction into NO_DEMAND, RISING, FALLING, or STABLE."""
    if avg_daily == 0.0 and recent_avg == 0.0:
        return "NO_DEMAND"
    if trend_pct >= threshold_pct:
        return "RISING"
    if trend_pct <= -threshold_pct:
        return "FALLING"
    return "STABLE"


def compute_demand_forecasts(
    consumption_df: pd.DataFrame,
    hospitals_df: pd.DataFrame | None = None,
    medicines_df: pd.DataFrame | None = None,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    recent_window_days: int = FORECAST_RECENT_WINDOW_DAYS,
    forecast_horizon_days: int = FORECAST_HORIZON_DAYS,
    recent_weight: float = FORECAST_RECENT_WEIGHT,
    trend_threshold_pct: float = FORECAST_TREND_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Compute historical averages, recent trends, and explainable demand forecasts.

    Every hospital-medicine pair present in hospitals_df x medicines_df (or in
    consumption_df if metadata DataFrames are omitted) receives a row. Zero
    consumption and missing history are handled safely without division by zero.
    """
    if recent_window_days <= 0:
        raise ValueError("recent_window_days must be positive.")
    if forecast_horizon_days <= 0:
        raise ValueError("forecast_horizon_days must be positive.")
    if not (0.0 <= recent_weight <= 1.0):
        raise ValueError("recent_weight must be between 0.0 and 1.0.")

    # Build canonical list of (hospital_id, medicine_id) pairs so zero-history pairs are included
    if hospitals_df is not None and medicines_df is not None and not hospitals_df.empty and not medicines_df.empty:
        pairs_df = (
            hospitals_df[["hospital_id"]]
            .assign(_key=1)
            .merge(medicines_df[["medicine_id"]].assign(_key=1), on="_key")
            .drop(columns="_key")
        )
    elif not consumption_df.empty:
        pairs_df = consumption_df[["hospital_id", "medicine_id"]].drop_duplicates().reset_index(drop=True)
    else:
        return pd.DataFrame(
            columns=[
                "hospital_id",
                "medicine_id",
                "history_days",
                "total_units_used",
                "avg_daily_consumption",
                "baseline_daily_avg",
                "recent_daily_avg",
                "trend_pct",
                "trend_direction",
                "predicted_daily_demand",
                "predicted_horizon_demand",
                "forecast_horizon_days",
                "forecast_explanation",
            ]
        )

    df = consumption_df.copy()
    if not df.empty:
        df["consumption_date"] = pd.to_datetime(df["consumption_date"]).dt.date
        df = df[df["consumption_date"] <= simulation_date].sort_values("consumption_date")

    records: list[dict[str, object]] = []
    baseline_weight = 1.0 - recent_weight

    for row in pairs_df.itertuples(index=False):
        hosp_id = row.hospital_id
        med_id = row.medicine_id

        if df.empty:
            group = df
        else:
            group = df[(df["hospital_id"] == hosp_id) & (df["medicine_id"] == med_id)]

        if group.empty:
            records.append(
                {
                    "hospital_id": hosp_id,
                    "medicine_id": med_id,
                    "history_days": 0,
                    "total_units_used": 0,
                    "avg_daily_consumption": 0.0,
                    "baseline_daily_avg": 0.0,
                    "recent_daily_avg": 0.0,
                    "trend_pct": 0.0,
                    "trend_direction": "NO_DEMAND",
                    "predicted_daily_demand": 0.0,
                    "predicted_horizon_demand": 0.0,
                    "forecast_horizon_days": forecast_horizon_days,
                    "forecast_explanation": "No historical consumption recorded; forecast set to 0.0 units/day.",
                }
            )
            continue

        units = group["units_used"].to_numpy(dtype=float)
        history_days = int(len(units))
        total_units = int(np.sum(units))
        avg_daily = float(np.mean(units))

        recent_slice = units[-recent_window_days:]
        recent_avg = float(np.mean(recent_slice))

        if history_days > recent_window_days:
            baseline_slice = units[:-recent_window_days]
            baseline_avg = float(np.mean(baseline_slice))
        else:
            baseline_avg = avg_daily

        if baseline_avg == 0.0:
            trend_pct = 100.0 if recent_avg > 0.0 else 0.0
        else:
            trend_pct = ((recent_avg - baseline_avg) / baseline_avg) * 100.0

        trend_direction = _classify_trend(
            avg_daily=avg_daily,
            recent_avg=recent_avg,
            trend_pct=trend_pct,
            threshold_pct=trend_threshold_pct,
        )

        if avg_daily == 0.0 and recent_avg == 0.0:
            predicted_daily = 0.0
            explanation = "Zero historical consumption recorded across window; forecast is 0.0 units/day."
        else:
            predicted_daily = max(0.0, (recent_weight * recent_avg) + (baseline_weight * avg_daily))
            explanation = (
                f"{int(round(recent_weight * 100))}% recent {len(recent_slice)}d avg ({recent_avg:.2f}/day) + "
                f"{int(round(baseline_weight * 100))}% {history_days}d avg ({avg_daily:.2f}/day); "
                f"trend {trend_pct:+.1f}% ({trend_direction})"
            )

        predicted_daily_rounded = round(predicted_daily, 2)
        records.append(
            {
                "hospital_id": hosp_id,
                "medicine_id": med_id,
                "history_days": history_days,
                "total_units_used": total_units,
                "avg_daily_consumption": round(avg_daily, 2),
                "baseline_daily_avg": round(baseline_avg, 2),
                "recent_daily_avg": round(recent_avg, 2),
                "trend_pct": round(trend_pct, 1),
                "trend_direction": trend_direction,
                "predicted_daily_demand": predicted_daily_rounded,
                "predicted_horizon_demand": round(predicted_daily_rounded * forecast_horizon_days, 2),
                "forecast_horizon_days": forecast_horizon_days,
                "forecast_explanation": explanation,
            }
        )

    result_df = pd.DataFrame(records)

    # Enrich with hospital and medicine names when provided
    if hospitals_df is not None and not hospitals_df.empty:
        result_df = result_df.merge(
            hospitals_df[["hospital_id", "name", "consumption_profile"]].rename(
                columns={"name": "hospital_name"}
            ),
            on="hospital_id",
            how="left",
        )
    if medicines_df is not None and not medicines_df.empty:
        result_df = result_df.merge(
            medicines_df[["medicine_id", "name", "category", "unit", "criticality"]].rename(
                columns={"name": "medicine_name"}
            ),
            on="medicine_id",
            how="left",
        )

    return result_df


def build_consumption_and_forecast_series(
    consumption_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    hospital_id: str,
    medicine_id: str,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    forecast_horizon_days: int = FORECAST_HORIZON_DAYS,
    rolling_window_days: int = FORECAST_RECENT_WINDOW_DAYS,
) -> pd.DataFrame:
    """Build a combined historical + rolling average + forward forecast series for plotting."""
    hist = consumption_df[
        (consumption_df["hospital_id"] == hospital_id)
        & (consumption_df["medicine_id"] == medicine_id)
    ].copy()

    if not hist.empty:
        hist["date"] = pd.to_datetime(hist["consumption_date"]).dt.date
        hist = hist[hist["date"] <= simulation_date].sort_values("date")
        hist["rolling_avg"] = hist["units_used"].rolling(window=rolling_window_days, min_periods=1).mean().round(2)
        hist_records = [
            {
                "date": r.date,
                "units": float(r.units_used),
                "series": "Historical Daily Usage",
            }
            for r in hist.itertuples(index=False)
        ] + [
            {
                "date": r.date,
                "units": float(r.rolling_avg),
                "series": f"{rolling_window_days}-Day Rolling Avg",
            }
            for r in hist.itertuples(index=False)
        ]
    else:
        hist_records = []

    match = forecasts_df[
        (forecasts_df["hospital_id"] == hospital_id)
        & (forecasts_df["medicine_id"] == medicine_id)
    ]
    predicted_daily = float(match["predicted_daily_demand"].iloc[0]) if not match.empty else 0.0

    forecast_records = [
        {
            "date": simulation_date + timedelta(days=day_offset),
            "units": predicted_daily,
            "series": "Predicted Daily Demand",
        }
        for day_offset in range(1, forecast_horizon_days + 1)
    ]

    return pd.DataFrame(hist_records + forecast_records)


def get_demand_forecasts(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    recent_window_days: int = FORECAST_RECENT_WINDOW_DAYS,
    forecast_horizon_days: int = FORECAST_HORIZON_DAYS,
    recent_weight: float = FORECAST_RECENT_WEIGHT,
    trend_threshold_pct: float = FORECAST_TREND_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Load tables from SQLite and return demand forecasts for all hospital-medicine pairs."""
    consumption_df = fetch_table_df("daily_consumption", db_path)
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)

    return compute_demand_forecasts(
        consumption_df=consumption_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        recent_window_days=recent_window_days,
        forecast_horizon_days=forecast_horizon_days,
        recent_weight=recent_weight,
        trend_threshold_pct=trend_threshold_pct,
    )

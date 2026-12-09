"""Shortage prediction and stockout risk classification for MediSentinel AI.

Calculates non-expired usable stock, predicted days of cover, estimated stockout
dates, and hospital-level shortage summaries using Pandas and NumPy.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    HIGH_SHORTAGE_DAYS,
    MODERATE_SHORTAGE_DAYS,
)
from src.db import fetch_table_df
from src.forecasting import compute_demand_forecasts


RISK_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MODERATE": 2,
    "HEALTHY": 3,
}


def classify_shortage_risk(
    days_of_cover: float,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
) -> str:
    """Classify shortage risk level from days of cover and configurable thresholds."""
    if not (0.0 <= critical_days <= high_days <= moderate_days):
        raise ValueError("Thresholds must satisfy 0 <= critical_days <= high_days <= moderate_days.")

    if days_of_cover <= critical_days:
        return "CRITICAL"
    if days_of_cover <= high_days:
        return "HIGH"
    if days_of_cover <= moderate_days:
        return "MODERATE"
    return "HEALTHY"


def compute_stockout_risks(
    batches_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
) -> pd.DataFrame:
    """Calculate usable stock, days of cover, stockout date, and risk level.

    Expired batches (expiry_date < simulation_date) are excluded from usable_stock
    and reported separately in expired_stock. Days of cover uses predicted_daily_demand
    from forecasting rather than raw stock counts alone.
    """
    if hospitals_df.empty or medicines_df.empty:
        return pd.DataFrame()

    # Build full hospital x medicine grid so zero-stock items are always evaluated
    grid_df = (
        hospitals_df[
            ["hospital_id", "name", "facility_type", "consumption_profile", "safety_buffer_days"]
        ]
        .rename(columns={"name": "hospital_name"})
        .assign(_key=1)
        .merge(
            medicines_df[["medicine_id", "name", "category", "unit", "criticality"]]
            .rename(columns={"name": "medicine_name"})
            .assign(_key=1),
            on="_key",
        )
        .drop(columns="_key")
    )

    if batches_df.empty:
        usable_agg = pd.DataFrame(columns=["hospital_id", "medicine_id", "usable_stock"])
        expired_agg = pd.DataFrame(columns=["hospital_id", "medicine_id", "expired_stock"])
    else:
        b_df = batches_df.copy()
        b_df["expiry_date_parsed"] = pd.to_datetime(b_df["expiry_date"]).dt.date
        b_df["is_expired"] = b_df["expiry_date_parsed"] < simulation_date

        usable_agg = (
            b_df[~b_df["is_expired"]]
            .groupby(["hospital_id", "medicine_id"], as_index=False)["quantity"]
            .sum()
            .rename(columns={"quantity": "usable_stock"})
        )
        expired_agg = (
            b_df[b_df["is_expired"]]
            .groupby(["hospital_id", "medicine_id"], as_index=False)["quantity"]
            .sum()
            .rename(columns={"quantity": "expired_stock"})
        )

    forecast_cols = [
        "hospital_id",
        "medicine_id",
        "avg_daily_consumption",
        "recent_daily_avg",
        "trend_pct",
        "trend_direction",
        "predicted_daily_demand",
    ]
    available_forecast_cols = [c for c in forecast_cols if c in forecasts_df.columns]
    merged = (
        grid_df.merge(usable_agg, on=["hospital_id", "medicine_id"], how="left")
        .merge(expired_agg, on=["hospital_id", "medicine_id"], how="left")
        .merge(forecasts_df[available_forecast_cols], on=["hospital_id", "medicine_id"], how="left")
    )

    merged["usable_stock"] = merged["usable_stock"].fillna(0).astype(int)
    merged["expired_stock"] = merged["expired_stock"].fillna(0).astype(int)
    for col in ("avg_daily_consumption", "recent_daily_avg", "trend_pct", "predicted_daily_demand"):
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0).astype(float)
    if "trend_direction" not in merged.columns:
        merged["trend_direction"] = "NO_DEMAND"
    merged["trend_direction"] = merged["trend_direction"].fillna("NO_DEMAND")

    # Days of cover uses predicted daily demand; zero demand yields infinite cover
    merged["days_of_cover"] = np.where(
        merged["predicted_daily_demand"] > 0.0,
        np.round(merged["usable_stock"] / merged["predicted_daily_demand"], 2),
        np.inf,
    )

    def _estimate_stockout(days_val: float) -> str | None:
        if not np.isfinite(days_val):
            return None
        days_int = max(0, int(np.floor(days_val)))
        return (simulation_date + timedelta(days=days_int)).isoformat()

    merged["estimated_stockout_date"] = [
        _estimate_stockout(val) for val in merged["days_of_cover"].tolist()
    ]

    merged["risk_level"] = [
        classify_shortage_risk(
            days_of_cover=float(val),
            critical_days=critical_days,
            high_days=high_days,
            moderate_days=moderate_days,
        )
        for val in merged["days_of_cover"].tolist()
    ]

    merged["below_safety_buffer"] = merged["days_of_cover"] < merged["safety_buffer_days"]
    merged["_risk_rank"] = merged["risk_level"].map(RISK_ORDER).fillna(99)
    merged = merged.sort_values(
        ["_risk_rank", "days_of_cover", "hospital_id", "medicine_id"]
    ).drop(columns="_risk_rank").reset_index(drop=True)

    return merged


def summarize_hospital_shortages(stockout_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate medicine stockout risks into a hospital-wise summary table."""
    if stockout_df.empty:
        return pd.DataFrame(
            columns=[
                "hospital_id",
                "hospital_name",
                "facility_type",
                "consumption_profile",
                "critical_count",
                "high_count",
                "moderate_count",
                "healthy_count",
                "min_days_of_cover",
                "total_usable_units",
                "total_expired_units",
            ]
        )

    rows: list[dict[str, object]] = []
    group_cols = ["hospital_id", "hospital_name", "facility_type", "consumption_profile"]
    for keys, group in stockout_df.groupby(group_cols, sort=True):
        hosp_id, hosp_name, fac_type, profile = keys
        counts = group["risk_level"].value_counts().to_dict()
        finite_cover = group.loc[np.isfinite(group["days_of_cover"]), "days_of_cover"]
        min_cover = round(float(finite_cover.min()), 2) if not finite_cover.empty else np.inf
        rows.append(
            {
                "hospital_id": hosp_id,
                "hospital_name": hosp_name,
                "facility_type": fac_type,
                "consumption_profile": profile,
                "critical_count": int(counts.get("CRITICAL", 0)),
                "high_count": int(counts.get("HIGH", 0)),
                "moderate_count": int(counts.get("MODERATE", 0)),
                "healthy_count": int(counts.get("HEALTHY", 0)),
                "min_days_of_cover": min_cover,
                "total_usable_units": int(group["usable_stock"].sum()),
                "total_expired_units": int(group["expired_stock"].sum()),
            }
        )

    summary_df = pd.DataFrame(rows)
    return summary_df.sort_values(
        ["critical_count", "high_count", "min_days_of_cover"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def get_stockout_risks(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    recent_window_days: int = FORECAST_RECENT_WINDOW_DAYS,
    forecast_horizon_days: int = FORECAST_HORIZON_DAYS,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load SQLite data and return (stockout_risks_df, hospital_summary_df)."""
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)
    batches_df = fetch_table_df("inventory_batches", db_path)
    consumption_df = fetch_table_df("daily_consumption", db_path)

    forecasts_df = compute_demand_forecasts(
        consumption_df=consumption_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        recent_window_days=recent_window_days,
        forecast_horizon_days=forecast_horizon_days,
    )

    stockout_df = compute_stockout_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
    )
    summary_df = summarize_hospital_shortages(stockout_df)
    return stockout_df, summary_df

"""Unit tests for src/forecasting.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.forecasting import (
    build_consumption_and_forecast_series,
    compute_demand_forecasts,
    get_demand_forecasts,
)
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def _make_daily_rows(
    hospital_id: str,
    medicine_id: str,
    values: list[int],
    end_date: date = TEST_SIM_DATE,
) -> pd.DataFrame:
    start = end_date - timedelta(days=len(values) - 1)
    return pd.DataFrame(
        [
            {
                "hospital_id": hospital_id,
                "medicine_id": medicine_id,
                "consumption_date": (start + timedelta(days=i)).isoformat(),
                "units_used": val,
            }
            for i, val in enumerate(values)
        ]
    )


def test_zero_consumption_handled_safely() -> None:
    """Zero daily consumption produces 0.0 forecast without NaN or division errors."""
    consumption_df = _make_daily_rows("H1", "M1", [0] * 14)
    forecasts = compute_demand_forecasts(consumption_df, simulation_date=TEST_SIM_DATE)

    assert len(forecasts) == 1
    row = forecasts.iloc[0]
    assert row["avg_daily_consumption"] == 0.0
    assert row["recent_daily_avg"] == 0.0
    assert row["trend_pct"] == 0.0
    assert row["trend_direction"] == "NO_DEMAND"
    assert row["predicted_daily_demand"] == 0.0
    assert row["predicted_horizon_demand"] == 0.0


def test_missing_consumption_history_for_hospital_medicine_pair() -> None:
    """Pairs present in hospitals x medicines without logs default safely to zero demand."""
    hospitals_df = pd.DataFrame([{"hospital_id": "H1", "name": "H1", "consumption_profile": "steady"}])
    medicines_df = pd.DataFrame([{"medicine_id": "M1", "name": "M1", "category": "Cat", "unit": "vials", "criticality": "HIGH"}])
    empty_consumption = pd.DataFrame(columns=["hospital_id", "medicine_id", "consumption_date", "units_used"])

    forecasts = compute_demand_forecasts(
        consumption_df=empty_consumption,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=TEST_SIM_DATE,
    )
    assert len(forecasts) == 1
    assert forecasts.iloc[0]["predicted_daily_demand"] == 0.0
    assert forecasts.iloc[0]["trend_direction"] == "NO_DEMAND"


def test_rising_and_falling_trends_are_detected() -> None:
    """Verify rising and falling consumption trends and weighted demand forecasts."""
    rising_values = [10] * 14 + [20] * 7
    falling_values = [30] * 14 + [15] * 7
    df = pd.concat(
        [
            _make_daily_rows("H1", "M_RISE", rising_values),
            _make_daily_rows("H1", "M_FALL", falling_values),
        ],
        ignore_index=True,
    )

    forecasts = compute_demand_forecasts(
        df,
        simulation_date=TEST_SIM_DATE,
        recent_window_days=7,
        forecast_horizon_days=10,
        recent_weight=0.6,
    )
    rise = forecasts[forecasts["medicine_id"] == "M_RISE"].iloc[0]
    fall = forecasts[forecasts["medicine_id"] == "M_FALL"].iloc[0]

    assert rise["trend_direction"] == "RISING"
    assert rise["trend_pct"] == 100.0
    # 0.6 * 20 + 0.4 * ((14*10 + 7*20)/21 = 13.3333) = 12 + 5.3333 = 17.33
    assert rise["predicted_daily_demand"] == 17.33
    assert rise["predicted_horizon_demand"] == 173.3

    assert fall["trend_direction"] == "FALLING"
    assert fall["trend_pct"] == -50.0
    assert fall["predicted_daily_demand"] < fall["avg_daily_consumption"]


def test_forecast_series_and_sqlite_integration(tmp_path: Path) -> None:
    """Verify end-to-end SQLite forecasting and chart series builder on temp DB."""
    test_db = tmp_path / "test_forecast.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    forecasts = get_demand_forecasts(db_path=test_db, simulation_date=TEST_SIM_DATE)
    assert len(forecasts) == 50  # 5 hospitals x 10 medicines
    assert (forecasts["predicted_daily_demand"] >= 0).all()
    assert forecasts["forecast_explanation"].str.len().gt(0).all()

    from src.db import fetch_table_df

    consumption_df = fetch_table_df("daily_consumption", test_db)
    series_df = build_consumption_and_forecast_series(
        consumption_df=consumption_df,
        forecasts_df=forecasts,
        hospital_id="HOSP-001",
        medicine_id="MED-001",
        simulation_date=TEST_SIM_DATE,
        forecast_horizon_days=14,
    )
    assert set(series_df["series"].unique()) == {
        "Historical Daily Usage",
        "7-Day Rolling Avg",
        "Predicted Daily Demand",
    }
    assert len(series_df[series_df["series"] == "Predicted Daily Demand"]) == 14

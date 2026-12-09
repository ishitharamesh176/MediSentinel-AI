"""Unit tests for src/stockout.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulator import generate_and_seed_database
from src.stockout import (
    classify_shortage_risk,
    compute_stockout_risks,
    get_stockout_risks,
    summarize_hospital_shortages,
)

TEST_SIM_DATE = date(2026, 12, 9)


def _sample_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    hospitals_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "name": "Hospital One",
                "facility_type": "General",
                "consumption_profile": "steady",
                "safety_buffer_days": 7,
            }
        ]
    )
    medicines_df = pd.DataFrame(
        [
            {
                "medicine_id": "M1",
                "name": "Medicine One",
                "category": "Emergency",
                "unit": "vials",
                "criticality": "CRITICAL",
            }
        ]
    )
    return hospitals_df, medicines_df


def test_zero_stock_with_positive_demand_is_critical() -> None:
    """Zero usable stock with positive predicted demand triggers CRITICAL risk today."""
    hospitals_df, medicines_df = _sample_metadata()
    empty_batches = pd.DataFrame(columns=["hospital_id", "medicine_id", "quantity", "expiry_date"])
    forecasts_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "avg_daily_consumption": 10.0,
                "recent_daily_avg": 10.0,
                "trend_pct": 0.0,
                "trend_direction": "STABLE",
                "predicted_daily_demand": 10.0,
            }
        ]
    )

    result = compute_stockout_risks(
        batches_df=empty_batches,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=TEST_SIM_DATE,
    )
    row = result.iloc[0]
    assert row["usable_stock"] == 0
    assert row["days_of_cover"] == 0.0
    assert row["estimated_stockout_date"] == TEST_SIM_DATE.isoformat()
    assert row["risk_level"] == "CRITICAL"


def test_zero_consumption_yields_healthy_and_no_stockout_date() -> None:
    """Zero predicted demand results in infinite cover and HEALTHY classification."""
    hospitals_df, medicines_df = _sample_metadata()
    batches_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "quantity": 0,
                "expiry_date": (TEST_SIM_DATE + timedelta(days=90)).isoformat(),
            }
        ]
    )
    forecasts_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "avg_daily_consumption": 0.0,
                "recent_daily_avg": 0.0,
                "trend_pct": 0.0,
                "trend_direction": "NO_DEMAND",
                "predicted_daily_demand": 0.0,
            }
        ]
    )

    result = compute_stockout_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=TEST_SIM_DATE,
    )
    row = result.iloc[0]
    assert np.isinf(row["days_of_cover"])
    assert row["estimated_stockout_date"] is None
    assert row["risk_level"] == "HEALTHY"


def test_expired_batches_excluded_from_usable_stock() -> None:
    """Expired stock must not inflate days_of_cover or hide a shortage."""
    hospitals_df, medicines_df = _sample_metadata()
    batches_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "quantity": 500,
                "expiry_date": (TEST_SIM_DATE - timedelta(days=1)).isoformat(),  # Expired
            },
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "quantity": 20,
                "expiry_date": (TEST_SIM_DATE + timedelta(days=60)).isoformat(),  # Usable
            },
        ]
    )
    forecasts_df = pd.DataFrame(
        [
            {
                "hospital_id": "H1",
                "medicine_id": "M1",
                "avg_daily_consumption": 10.0,
                "recent_daily_avg": 10.0,
                "trend_pct": 0.0,
                "trend_direction": "STABLE",
                "predicted_daily_demand": 10.0,
            }
        ]
    )

    result = compute_stockout_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=TEST_SIM_DATE,
    )
    row = result.iloc[0]
    assert row["usable_stock"] == 20
    assert row["expired_stock"] == 500
    assert row["days_of_cover"] == 2.0
    assert row["estimated_stockout_date"] == (TEST_SIM_DATE + timedelta(days=2)).isoformat()
    assert row["risk_level"] == "CRITICAL"


def test_configurable_thresholds_and_healthy_inventory() -> None:
    """Verify all risk levels and configurable thresholds work as expected."""
    assert classify_shortage_risk(2.5, critical_days=3, high_days=7, moderate_days=14) == "CRITICAL"
    assert classify_shortage_risk(5.0, critical_days=3, high_days=7, moderate_days=14) == "HIGH"
    assert classify_shortage_risk(10.0, critical_days=3, high_days=7, moderate_days=14) == "MODERATE"
    assert classify_shortage_risk(20.0, critical_days=3, high_days=7, moderate_days=14) == "HEALTHY"
    # Custom threshold shift
    assert classify_shortage_risk(4.5, critical_days=5, high_days=10, moderate_days=20) == "CRITICAL"


def test_stockout_integration_with_temp_sqlite(tmp_path: Path) -> None:
    """Verify SQLite stockout calculation and hospital-wise summary on seeded temp DB."""
    test_db = tmp_path / "test_stockout.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    stockout_df, summary_df = get_stockout_risks(db_path=test_db, simulation_date=TEST_SIM_DATE)
    assert len(stockout_df) == 50
    assert len(summary_df) == 5
    assert summary_df["critical_count"].sum() >= 1
    assert (summary_df["healthy_count"] >= 0).all()
    assert summarize_hospital_shortages(stockout_df).equals(summary_df)

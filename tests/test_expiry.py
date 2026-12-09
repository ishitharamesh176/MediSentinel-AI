"""Unit tests for src/expiry.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.expiry import compute_expiry_risks, get_expiry_risks
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def test_expired_batches_not_counted_as_usable_stock() -> None:
    """Expired batches must have usable_quantity=0, EXPIRED status, and full wastage."""
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B-EXP",
                "hospital_id": "H1",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L1",
                "quantity": 100,
                "received_date": (TEST_SIM_DATE - timedelta(days=90)).isoformat(),
                "expiry_date": (TEST_SIM_DATE - timedelta(days=2)).isoformat(),
                "unit_cost_usd": 5.0,
            }
        ]
    )
    forecasts_df = pd.DataFrame(
        [{"hospital_id": "H1", "medicine_id": "M1", "predicted_daily_demand": 10.0}]
    )

    result = compute_expiry_risks(batches_df, forecasts_df, simulation_date=TEST_SIM_DATE)
    row = result.iloc[0]
    assert row["is_expired"] == True  # noqa: E712
    assert row["usable_quantity"] == 0
    assert pd.isna(row["fefo_rank"])
    assert row["estimated_consumed_before_expiry"] == 0.0
    assert row["potential_wastage_units"] == 100.0
    assert row["potential_wastage_value_usd"] == 500.0
    assert row["expiry_status"] == "EXPIRED"


def test_near_expiry_fefo_consumption_and_wastage() -> None:
    """Verify FEFO allocates earliest-expiring batch first and computes remaining wastage."""
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B-LATER",
                "hospital_id": "H1",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L2",
                "quantity": 30,
                "received_date": (TEST_SIM_DATE - timedelta(days=5)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=12)).isoformat(),
                "unit_cost_usd": 10.0,
            },
            {
                "batch_id": "B-SOONER",
                "hospital_id": "H1",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L1",
                "quantity": 40,
                "received_date": (TEST_SIM_DATE - timedelta(days=20)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=10)).isoformat(),
                "unit_cost_usd": 10.0,
            },
        ]
    )
    forecasts_df = pd.DataFrame(
        [{"hospital_id": "H1", "medicine_id": "M1", "predicted_daily_demand": 5.0}]
    )

    result = compute_expiry_risks(batches_df, forecasts_df, simulation_date=TEST_SIM_DATE)
    sooner = result[result["batch_id"] == "B-SOONER"].iloc[0]
    later = result[result["batch_id"] == "B-LATER"].iloc[0]

    # B-SOONER (rank 1): 40 units consumed in 8 days (< 10 days to expiry) -> 0 wastage
    assert sooner["fefo_rank"] == 1
    assert sooner["usable_quantity"] == 40
    assert sooner["estimated_consumed_before_expiry"] == 40.0
    assert sooner["potential_wastage_units"] == 0.0
    assert sooner["can_consume_before_expiry"] == True  # noqa: E712
    assert sooner["expiry_status"] == "CRITICAL_EXPIRY"

    # B-LATER (rank 2): starts at day 8, only 4 days left before day 12 -> 4 * 5 = 20 consumed, 10 wasted
    assert later["fefo_rank"] == 2
    assert later["usable_quantity"] == 30
    assert later["estimated_consumed_before_expiry"] == 20.0
    assert later["potential_wastage_units"] == 10.0
    assert later["potential_wastage_value_usd"] == 100.0
    assert later["can_consume_before_expiry"] == False  # noqa: E712
    assert later["expiry_status"] == "CRITICAL_EXPIRY"


def test_zero_consumption_causes_full_batch_wastage() -> None:
    """Zero demand means a usable batch cannot be consumed before expiry."""
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B-ZERO-DEMAND",
                "hospital_id": "H1",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L1",
                "quantity": 50,
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=25)).isoformat(),
                "unit_cost_usd": 4.0,
            }
        ]
    )
    forecasts_df = pd.DataFrame(
        [{"hospital_id": "H1", "medicine_id": "M1", "predicted_daily_demand": 0.0}]
    )

    result = compute_expiry_risks(batches_df, forecasts_df, simulation_date=TEST_SIM_DATE)
    row = result.iloc[0]
    assert row["usable_quantity"] == 50
    assert row["estimated_consumed_before_expiry"] == 0.0
    assert row["potential_wastage_units"] == 50.0
    assert row["can_consume_before_expiry"] == False  # noqa: E712
    assert row["expiry_status"] == "CRITICAL_EXPIRY"


def test_healthy_long_expiry_batch_is_safe() -> None:
    """Long-dated batch well covered by demand has SAFE status and zero wastage."""
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B-SAFE",
                "hospital_id": "H1",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L1",
                "quantity": 100,
                "received_date": (TEST_SIM_DATE - timedelta(days=5)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=180)).isoformat(),
                "unit_cost_usd": 3.0,
            }
        ]
    )
    forecasts_df = pd.DataFrame(
        [{"hospital_id": "H1", "medicine_id": "M1", "predicted_daily_demand": 10.0}]
    )

    result = compute_expiry_risks(batches_df, forecasts_df, simulation_date=TEST_SIM_DATE)
    row = result.iloc[0]
    assert row["usable_quantity"] == 100
    assert row["potential_wastage_units"] == 0.0
    assert row["can_consume_before_expiry"] == True  # noqa: E712
    assert row["expiry_status"] == "SAFE"


def test_expiry_integration_with_temp_sqlite(tmp_path: Path) -> None:
    """Verify FEFO expiry analysis runs cleanly on seeded temporary SQLite DB."""
    test_db = tmp_path / "test_expiry.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    expiry_df = get_expiry_risks(db_path=test_db, simulation_date=TEST_SIM_DATE)
    assert len(expiry_df) > 0
    assert (expiry_df["is_near_expiry"]).any()
    assert (expiry_df["potential_wastage_units"] > 0).any()

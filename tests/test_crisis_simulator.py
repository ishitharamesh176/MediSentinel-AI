"""Unit tests for src/crisis_simulator.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.crisis_simulator import (
    CrisisScenario,
    run_crisis_simulation,
    run_crisis_simulation_from_frames,
)
from src.db import ALL_TABLES, fetch_table_df
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def _sample_network() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hospitals_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "name": "Receiver Hospital",
                "city": "North",
                "region": "Metro",
                "facility_type": "Trauma",
                "bed_capacity": 400,
                "cold_chain_capable": 1,
                "consumption_profile": "steady",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "name": "Donor Hospital",
                "city": "Central",
                "region": "Metro",
                "facility_type": "Regional",
                "bed_capacity": 500,
                "cold_chain_capable": 1,
                "consumption_profile": "steady",
                "safety_buffer_days": 7,
            },
        ]
    )
    medicines_df = pd.DataFrame(
        [
            {
                "medicine_id": "M1",
                "name": "Insulin",
                "category": "Endocrine",
                "unit": "vials",
                "criticality": "CRITICAL",
                "requires_cold_chain": 1,
                "unit_cost_usd": 25.0,
                "shelf_life_days": 365,
            }
        ]
    )
    suppliers_df = pd.DataFrame(
        [
            {
                "supplier_id": "S1",
                "name": "ColdCore",
                "region": "Metro",
                "avg_lead_time_days": 2,
                "min_order_qty": 20,
                "reliability_score": 0.96,
                "cold_chain_certified": 1,
            }
        ]
    )
    routes_df = pd.DataFrame(
        [
            {
                "route_id": "R1",
                "origin_hospital_id": "H_DONOR",
                "destination_hospital_id": "H_RECV",
                "distance_km": 30.0,
                "transit_hours": 4.0,
                "cold_chain_supported": 1,
                "transfer_cost_per_unit": 0.5,
                "is_active": 1,
            }
        ]
    )
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B_RECV",
                "hospital_id": "H_RECV",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L1",
                "quantity": 15,  # 1.5 days cover at 10/day
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=90)).isoformat(),
                "unit_cost_usd": 25.0,
            },
            {
                "batch_id": "B_DONOR_1",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L2",
                "quantity": 250,
                "received_date": (TEST_SIM_DATE - timedelta(days=20)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=45)).isoformat(),
                "unit_cost_usd": 25.0,
            },
            {
                "batch_id": "B_DONOR_2",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "supplier_id": "S1",
                "lot_number": "L3",
                "quantity": 200,
                "received_date": (TEST_SIM_DATE - timedelta(days=5)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=180)).isoformat(),
                "unit_cost_usd": 25.0,
            },
        ]
    )
    consumption_rows = []
    for day_idx in range(14):
        d_str = (TEST_SIM_DATE - timedelta(days=13 - day_idx)).isoformat()
        consumption_rows.append({"hospital_id": "H_RECV", "medicine_id": "M1", "consumption_date": d_str, "units_used": 10})
        consumption_rows.append({"hospital_id": "H_DONOR", "medicine_id": "M1", "consumption_date": d_str, "units_used": 10})
    consumption_df = pd.DataFrame(consumption_rows)
    return hospitals_df, medicines_df, batches_df, consumption_df, routes_df, suppliers_df


def test_demand_surge_increases_forecast_and_preserves_baseline() -> None:
    """50% demand surge scales predicted_daily_demand by 1.5x without altering baseline."""
    h, m, b, c, r, s = _sample_network()
    scenario = CrisisScenario(demand_surge_pct=50.0)

    res = run_crisis_simulation_from_frames(h, m, b, c, r, s, scenario, simulation_date=TEST_SIM_DATE)

    base_demand = float(res.baseline.forecasts.iloc[0]["predicted_daily_demand"])
    crisis_demand = float(res.crisis.forecasts.iloc[0]["predicted_daily_demand"])
    assert base_demand == 10.0
    assert crisis_demand == 15.0

    # Baseline cover remains 1.5d while crisis cover drops to 1.0d
    base_recv = res.baseline.stockout[res.baseline.stockout["hospital_id"] == "H_RECV"].iloc[0]
    crisis_recv = res.crisis.stockout[res.crisis.stockout["hospital_id"] == "H_RECV"].iloc[0]
    assert base_recv["days_of_cover"] == 1.5
    assert crisis_recv["days_of_cover"] == 1.0


def test_delivery_delay_blocks_late_redistribution_and_flags_impact() -> None:
    """Delivery delay exceeding receiver cover cancels transfer and logs delayed impact."""
    h, m, b, c, r, s = _sample_network()
    # Baseline route is 4h (< 1.5d cover); +2.0 days (+48h -> 52h = 2.17d) arrives after 1.5d stockout
    scenario = CrisisScenario(delivery_delay_days=2.0)

    res = run_crisis_simulation_from_frames(h, m, b, c, r, s, scenario, simulation_date=TEST_SIM_DATE)

    assert not res.baseline.redistribution.recommendations.empty
    assert res.crisis.redistribution.recommendations.empty
    assert not res.delayed_delivery_impacts.empty
    assert "REDISTRIBUTION_DELAYED_PAST_STOCKOUT" in res.delayed_delivery_impacts["impact_type"].tolist()


def test_recalled_batch_excluded_from_usable_stock() -> None:
    """Recalled batch is removed from simulated usable stock while baseline stays intact."""
    h, m, b, c, r, s = _sample_network()
    scenario = CrisisScenario(recalled_medicine_id="M1", recalled_batch_id="B_DONOR_1")

    res = run_crisis_simulation_from_frames(h, m, b, c, r, s, scenario, simulation_date=TEST_SIM_DATE)

    assert res.baseline.metrics["total_usable_stock"] == 465
    assert res.crisis.metrics["total_usable_stock"] == 215
    assert res.crisis.metrics["recalled_units"] == 250
    assert res.recalled_batches["batch_id"].tolist() == ["B_DONOR_1"]
    assert "B_DONOR_1" not in res.crisis.expiry["batch_id"].tolist()


def test_combined_crisis_and_original_database_untouched(tmp_path: Path) -> None:
    """Combined crisis works end-to-end and never modifies the underlying SQLite DB."""
    test_db = tmp_path / "test_crisis.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)
    before_tables = {t: fetch_table_df(t, test_db) for t in ALL_TABLES}

    scenario = CrisisScenario(
        demand_surge_pct=40.0,
        delivery_delay_days=2.0,
        recalled_medicine_id="MED-004",
        recalled_batch_id="BAT-0025",
    )
    res = run_crisis_simulation(scenario=scenario, db_path=test_db, simulation_date=TEST_SIM_DATE)

    assert res.crisis.metrics["recalled_units"] == 551
    assert res.crisis.metrics["recommended_order_units"] > res.baseline.metrics["recommended_order_units"]
    assert res.crisis.metrics["units_redistributed"] < res.baseline.metrics["units_redistributed"]

    # Verify original SQLite database was not modified
    after_tables = {t: fetch_table_df(t, test_db) for t in ALL_TABLES}
    for table_name in ALL_TABLES:
        assert before_tables[table_name].equals(after_tables[table_name]), f"{table_name} was modified!"

"""Unit tests for src/procurement.py."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.procurement import compute_procurement_plan, get_action_engine_plan
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def test_procurement_decreases_when_feasible_transfers_cover_shortages() -> None:
    """Incoming transfers reduce remaining procurement; outbound transfers are subtracted."""
    medicines_df = pd.DataFrame(
        [
            {
                "medicine_id": "M1",
                "name": "Insulin",
                "requires_cold_chain": 1,
                "unit_cost_usd": 20.0,
            }
        ]
    )
    suppliers_df = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-1",
                "name": "ColdMed Supply",
                "avg_lead_time_days": 3,
                "min_order_qty": 25,
                "reliability_score": 0.95,
                "cold_chain_certified": 1,
            }
        ]
    )
    stockout_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "hospital_name": "Receiver General",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 20,
                "predicted_daily_demand": 10.0,  # 14d horizon -> 140 units needed
            },
            {
                "hospital_id": "H_DONOR",
                "hospital_name": "Donor Hub",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 200,  # 14d horizon -> 140 units needed
                "predicted_daily_demand": 10.0,
            },
        ]
    )

    no_transfers = pd.DataFrame(columns=["from_hospital_id", "to_hospital_id", "medicine_id", "recommended_qty"])
    baseline_proc = compute_procurement_plan(
        stockout_df=stockout_df,
        redistribution_df=no_transfers,
        medicines_df=medicines_df,
        suppliers_df=suppliers_df,
        simulation_date=TEST_SIM_DATE,
        planning_horizon_days=14,
    )
    assert baseline_proc.iloc[0]["remaining_shortage_qty"] == 120
    assert baseline_proc.iloc[0]["recommended_order_qty"] == 120

    # Transfer 80 units from H_DONOR -> H_RECV
    transfers_df = pd.DataFrame(
        [
            {
                "from_hospital_id": "H_DONOR",
                "to_hospital_id": "H_RECV",
                "medicine_id": "M1",
                "recommended_qty": 80,
            }
        ]
    )
    with_transfers_proc = compute_procurement_plan(
        stockout_df=stockout_df,
        redistribution_df=transfers_df,
        medicines_df=medicines_df,
        suppliers_df=suppliers_df,
        simulation_date=TEST_SIM_DATE,
        planning_horizon_days=14,
    )

    recv_row = with_transfers_proc[with_transfers_proc["hospital_id"] == "H_RECV"].iloc[0]
    assert recv_row["incoming_transfer_qty"] == 80
    assert recv_row["projected_stock_after_transfers"] == 100
    assert recv_row["remaining_shortage_qty"] == 40
    assert recv_row["recommended_order_qty"] == 40  # Decreased from 120 to 40
    assert "inbound transfer" in recv_row["explanation"]

    # H_DONOR has 200 - 80 = 120 projected stock vs 140 demand -> needs 20 (MOQ raises to 25),
    # proving outbound transfers are deducted and stock is never double-counted.
    donor_row = with_transfers_proc[with_transfers_proc["hospital_id"] == "H_DONOR"].iloc[0]
    assert donor_row["outbound_transfer_qty"] == 80
    assert donor_row["projected_stock_after_transfers"] == 120
    assert donor_row["remaining_shortage_qty"] == 20
    assert donor_row["recommended_order_qty"] == 25


def test_action_engine_integration_with_temp_sqlite(tmp_path: Path) -> None:
    """Verify end-to-end redistribution + procurement pipeline on temp SQLite DB."""
    test_db = tmp_path / "test_procurement.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    plan, proc_df = get_action_engine_plan(
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
        planning_horizon_days=14,
    )

    assert not plan.recommendations.empty
    assert not proc_df.empty
    assert (proc_df["recommended_order_qty"] > 0).all()
    assert proc_df["explanation"].str.len().gt(0).all()

    # Covered critical receivers should have zero residual procurement for the 14d horizon
    covered_pairs = set(
        zip(
            plan.receiver_coverage[plan.receiver_coverage["coverage_status"] == "FULLY_COVERED"]["hospital_id"],
            plan.receiver_coverage[plan.receiver_coverage["coverage_status"] == "FULLY_COVERED"]["medicine_id"],
        )
    )
    proc_pairs = set(zip(proc_df["hospital_id"], proc_df["medicine_id"]))
    assert covered_pairs.isdisjoint(proc_pairs)

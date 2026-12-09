"""Unit tests for src/redistribution.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.redistribution import get_redistribution_plan, plan_redistribution
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def _base_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hospitals_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "name": "Receiver General",
                "facility_type": "General",
                "consumption_profile": "steady",
                "cold_chain_capable": 1,
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_RECV_2",
                "name": "Receiver Two",
                "facility_type": "General",
                "consumption_profile": "steady",
                "cold_chain_capable": 1,
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "name": "Donor Hub",
                "facility_type": "Regional",
                "consumption_profile": "steady",
                "cold_chain_capable": 1,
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
                "unit_cost_usd": 20.0,
            }
        ]
    )
    routes_df = pd.DataFrame(
        [
            {
                "route_id": "R1",
                "origin_hospital_id": "H_DONOR",
                "destination_hospital_id": "H_RECV",
                "distance_km": 25.0,
                "transit_hours": 1.0,
                "cold_chain_supported": 1,
                "transfer_cost_per_unit": 0.5,
                "is_active": 1,
            },
            {
                "route_id": "R2",
                "origin_hospital_id": "H_DONOR",
                "destination_hospital_id": "H_RECV_2",
                "distance_km": 35.0,
                "transit_hours": 1.5,
                "cold_chain_supported": 1,
                "transfer_cost_per_unit": 0.6,
                "is_active": 1,
            },
        ]
    )
    return hospitals_df, medicines_df, routes_df


def test_donor_safety_buffer_never_violated_and_no_surplus_never_donates() -> None:
    """Donor stock cannot drop below safety buffer; zero-surplus hospital never donates."""
    hospitals_df, medicines_df, routes_df = _base_tables()
    stockout_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "hospital_name": "Receiver General",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 10,
                "predicted_daily_demand": 10.0,
                "days_of_cover": 1.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=1)).isoformat(),
                "risk_level": "CRITICAL",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_RECV_2",
                "hospital_name": "Receiver Two",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 60,  # <= 70 safety stock (no surplus!)
                "predicted_daily_demand": 10.0,
                "days_of_cover": 6.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=6)).isoformat(),
                "risk_level": "HIGH",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "hospital_name": "Donor Hub",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 100,  # 7d buffer = 70 -> max 30 transferable
                "predicted_daily_demand": 10.0,
                "days_of_cover": 10.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=10)).isoformat(),
                "risk_level": "MODERATE",
                "safety_buffer_days": 7,
            },
        ]
    )
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B_DONOR",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L1",
                "quantity": 100,
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=120)).isoformat(),
            },
            {
                "batch_id": "B_NOSURPLUS",
                "hospital_id": "H_RECV_2",
                "medicine_id": "M1",
                "lot_number": "L2",
                "quantity": 60,
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=120)).isoformat(),
            },
        ]
    )

    plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=TEST_SIM_DATE,
    )

    recs = plan.recommendations
    assert len(recs) == 1
    assert recs.iloc[0]["from_hospital_id"] == "H_DONOR"
    assert recs.iloc[0]["to_hospital_id"] == "H_RECV"  # CRITICAL prioritized over HIGH
    assert recs.iloc[0]["recommended_qty"] == 30
    assert recs.iloc[0]["donor_usable_after"] == 70
    assert recs.iloc[0]["status"] == "PROPOSED"
    assert (recs["recommended_qty"] > 0).all()
    assert (plan.donor_verification["buffer_preserved"]).all()
    eligible = plan.donor_verification[plan.donor_verification["is_eligible_donor"]]
    assert (eligible["meets_safety_buffer"]).all()
    no_surplus = plan.donor_verification[~plan.donor_verification["is_eligible_donor"]]
    assert (no_surplus["proposed_outbound_qty"] == 0).all()
    assert "H_RECV_2" not in recs["from_hospital_id"].tolist()


def test_expired_batches_never_transferred_and_fefo_order_respected() -> None:
    """Expired batches are skipped; non-expired batches are allocated earliest-expiry first."""
    hospitals_df, medicines_df, routes_df = _base_tables()
    stockout_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "hospital_name": "Receiver General",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 10,
                "predicted_daily_demand": 5.0,  # 14d target = 70 -> deficit 60
                "days_of_cover": 2.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=2)).isoformat(),
                "risk_level": "CRITICAL",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "hospital_name": "Donor Hub",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 120,  # Excludes expired 200-unit batch; buffer = 35 -> max 85
                "predicted_daily_demand": 5.0,
                "days_of_cover": 24.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=24)).isoformat(),
                "risk_level": "HEALTHY",
                "safety_buffer_days": 7,
            },
        ]
    )
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B_EXPIRED",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L0",
                "quantity": 200,
                "received_date": (TEST_SIM_DATE - timedelta(days=90)).isoformat(),
                "expiry_date": (TEST_SIM_DATE - timedelta(days=1)).isoformat(),
            },
            {
                "batch_id": "B_FRESH",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L2",
                "quantity": 80,
                "received_date": (TEST_SIM_DATE - timedelta(days=5)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=200)).isoformat(),
            },
            {
                "batch_id": "B_EARLY_FEFO",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L1",
                "quantity": 40,
                "received_date": (TEST_SIM_DATE - timedelta(days=30)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=25)).isoformat(),
            },
        ]
    )

    plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=TEST_SIM_DATE,
    )

    recs = plan.recommendations
    assert "B_EXPIRED" not in recs["batch_id"].tolist()
    assert recs["batch_id"].tolist() == ["B_EARLY_FEFO", "B_FRESH"]
    assert recs["recommended_qty"].tolist() == [40, 20]


def test_late_delivery_transfers_are_not_recommended() -> None:
    """Transfers arriving after the receiver's estimated stockout date are rejected."""
    hospitals_df, medicines_df, routes_df = _base_tables()
    routes_df.loc[routes_df["route_id"] == "R1", "transit_hours"] = 72.0  # 3 days > 1 day cover

    stockout_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "hospital_name": "Receiver General",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 10,
                "predicted_daily_demand": 10.0,
                "days_of_cover": 1.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=1)).isoformat(),
                "risk_level": "CRITICAL",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "hospital_name": "Donor Hub",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 300,
                "predicted_daily_demand": 5.0,
                "days_of_cover": 60.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=60)).isoformat(),
                "risk_level": "HEALTHY",
                "safety_buffer_days": 7,
            },
        ]
    )
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B_DONOR",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L1",
                "quantity": 300,
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=120)).isoformat(),
            }
        ]
    )

    plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=TEST_SIM_DATE,
    )
    assert plan.recommendations.empty
    assert plan.receiver_coverage.iloc[0]["coverage_status"] == "UNCOVERED"


def test_no_duplicate_batch_allocation_across_multiple_receivers() -> None:
    """Two shortage receivers competing for the same donor batch never exceed batch stock."""
    hospitals_df, medicines_df, routes_df = _base_tables()
    stockout_df = pd.DataFrame(
        [
            {
                "hospital_id": "H_RECV",
                "hospital_name": "Receiver General",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 5,
                "predicted_daily_demand": 5.0,  # deficit 65
                "days_of_cover": 1.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=1)).isoformat(),
                "risk_level": "CRITICAL",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_RECV_2",
                "hospital_name": "Receiver Two",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 10,
                "predicted_daily_demand": 5.0,  # deficit 60
                "days_of_cover": 2.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=2)).isoformat(),
                "risk_level": "CRITICAL",
                "safety_buffer_days": 7,
            },
            {
                "hospital_id": "H_DONOR",
                "hospital_name": "Donor Hub",
                "medicine_id": "M1",
                "medicine_name": "Insulin",
                "unit": "vials",
                "criticality": "CRITICAL",
                "usable_stock": 115,  # buffer 35 -> max 80 transferable
                "predicted_daily_demand": 5.0,
                "days_of_cover": 23.0,
                "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=23)).isoformat(),
                "risk_level": "HEALTHY",
                "safety_buffer_days": 7,
            },
        ]
    )
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B_SINGLE",
                "hospital_id": "H_DONOR",
                "medicine_id": "M1",
                "lot_number": "L1",
                "quantity": 115,
                "received_date": (TEST_SIM_DATE - timedelta(days=10)).isoformat(),
                "expiry_date": (TEST_SIM_DATE + timedelta(days=90)).isoformat(),
            }
        ]
    )

    plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=TEST_SIM_DATE,
    )

    recs = plan.recommendations
    assert recs["recommended_qty"].sum() == 80  # Never exceeds 115 - 35 = 80
    assert recs[recs["batch_id"] == "B_SINGLE"]["recommended_qty"].sum() <= 115
    assert (recs["recommended_qty"] > 0).all()
    assert (plan.donor_verification["buffer_preserved"]).all()


def test_redistribution_integration_with_temp_sqlite(tmp_path: Path) -> None:
    """Verify redistribution plan runs cleanly on seeded temporary SQLite DB."""
    test_db = tmp_path / "test_redist.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    plan = get_redistribution_plan(db_path=test_db, simulation_date=TEST_SIM_DATE)
    assert not plan.recommendations.empty
    assert (plan.recommendations["recommended_qty"] > 0).all()
    assert (plan.recommendations["status"] == "PROPOSED").all()
    assert (plan.donor_verification["buffer_preserved"]).all()

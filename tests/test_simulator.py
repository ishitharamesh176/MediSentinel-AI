"""Phase 1 tests for SQLite schema, reproducible simulation, and seeded scenarios.

All tests run against an isolated temporary SQLite database (pytest's tmp_path)
so the main application database is never modified or overwritten.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from src.db import ALL_TABLES, fetch_table_counts, fetch_table_df
from src.simulator import compute_phase1_health_summary, generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)
TEST_SEED = 42


def test_schema_creates_all_seven_tables(tmp_path: Path) -> None:
    """Verify all 7 required tables exist and are populated in a temp database."""
    test_db = tmp_path / "test_medisentinel.db"
    counts = generate_and_seed_database(
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
        seed=TEST_SEED,
    )

    assert set(counts.keys()) == set(ALL_TABLES)
    for table_name in ALL_TABLES:
        assert counts[table_name] > 0, f"Expected non-empty table: {table_name}"


def test_reset_is_idempotent_without_duplicates(tmp_path: Path) -> None:
    """Running reset/regenerate twice produces identical counts and zero duplicates."""
    test_db = tmp_path / "test_reset.db"
    first_counts = generate_and_seed_database(
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
        seed=TEST_SEED,
    )
    second_counts = generate_and_seed_database(
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
        seed=TEST_SEED,
    )

    assert first_counts == second_counts
    assert fetch_table_counts(test_db) == first_counts

    batches = fetch_table_df("inventory_batches", test_db)
    assert batches["batch_id"].is_unique

    routes = fetch_table_df("transport_routes", test_db)
    assert routes["route_id"].is_unique


def test_reproducibility_with_fixed_seed_and_date(tmp_path: Path) -> None:
    """Same simulation date and random seed generate identical records across databases."""
    db_one = tmp_path / "sim_one.db"
    db_two = tmp_path / "sim_two.db"

    generate_and_seed_database(db_path=db_one, simulation_date=TEST_SIM_DATE, seed=TEST_SEED)
    generate_and_seed_database(db_path=db_two, simulation_date=TEST_SIM_DATE, seed=TEST_SEED)

    for table_name in ALL_TABLES:
        df_one = fetch_table_df(table_name, db_one)
        df_two = fetch_table_df(table_name, db_two)
        assert df_one.equals(df_two), f"Mismatch in reproducible output for {table_name}"


def test_seeded_data_has_no_patient_columns_and_valid_values(tmp_path: Path) -> None:
    """Ensure simulated operational data contains no patient fields and no negative values."""
    test_db = tmp_path / "test_privacy.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=TEST_SEED)

    forbidden_terms = {"patient", "ssn", "mrn", "dob", "birth", "diagnosis"}
    for table_name in ALL_TABLES:
        df = fetch_table_df(table_name, test_db)
        for col in df.columns:
            assert not any(term in col.lower() for term in forbidden_terms), (
                f"Forbidden column {col!r} found in {table_name}"
            )

    batches = fetch_table_df("inventory_batches", test_db)
    consumption = fetch_table_df("daily_consumption", test_db)
    assert (batches["quantity"] >= 0).all()
    assert (consumption["units_used"] >= 0).all()
    assert (batches["expiry_date"] >= batches["received_date"]).all()


def test_seeded_shortage_surplus_near_expiry_and_patterns(tmp_path: Path) -> None:
    """Verify seeded scenarios required for Phases 2-4 are present."""
    test_db = tmp_path / "test_scenarios.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=TEST_SEED)

    health = compute_phase1_health_summary(db_path=test_db, simulation_date=TEST_SIM_DATE)

    # 1. At least one facility with a predicted medicine shortage
    assert len(health["shortages"]) >= 1

    # 2. At least one facility with transferable surplus
    assert len(health["surplus"]) >= 1

    # 3. At least one near-expiry batch
    assert len(health["near_expiry"]) >= 1

    # 4. Different consumption patterns across facilities
    patterns = health["facility_patterns"]
    assert patterns["consumption_profile"].nunique() == 5
    assert patterns["mean_daily_units"].max() > patterns["mean_daily_units"].min() * 3.0

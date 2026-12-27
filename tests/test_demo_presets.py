"""Unit tests for ui/demo_presets.py."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.db import fetch_table_df
from src.expiry import compute_expiry_risks
from src.forecasting import compute_demand_forecasts
from src.simulator import generate_and_seed_database
from src.stockout import compute_stockout_risks
from ui.demo_presets import (
    DEMO_EXPIRED_BATCH_ID,
    DEMO_PRESETS,
    apply_expired_batch_demo_preview,
    build_demo_presets,
    resolve_recall_batch,
    style_status_columns,
)

TEST_SIM_DATE = date(2026, 12, 9)


def test_build_demo_presets_resolves_recall_batch_dynamically_across_seeds(tmp_path: Path) -> None:
    """Recall and Combined Crisis presets resolve actual seeded batches for any random seed."""
    for seed in (42, 123):
        test_db = tmp_path / f"presets_{seed}.db"
        generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=seed)

        batches_df = fetch_table_df("inventory_batches", test_db)
        medicines_df = fetch_table_df("medicines", test_db)
        hospitals_df = fetch_table_df("hospitals", test_db)

        presets = build_demo_presets(
            batches_df=batches_df,
            medicines_df=medicines_df,
            hospitals_df=hospitals_df,
            simulation_date=TEST_SIM_DATE,
        )
        assert len(presets) == 5
        recall_preset = presets[3]
        combined_preset = presets[4]

        batch_id = recall_preset.scenario.recalled_batch_id
        assert batch_id is not None
        assert batch_id == combined_preset.scenario.recalled_batch_id

        batch_row = batches_df[batches_df["batch_id"] == batch_id].iloc[0]
        hosp_name = hospitals_df.loc[hospitals_df["hospital_id"] == batch_row["hospital_id"], "name"].iloc[0]
        med_row = medicines_df[medicines_df["medicine_id"] == batch_row["medicine_id"]].iloc[0]

        assert batch_id in recall_preset.description
        assert str(int(batch_row["quantity"])) in recall_preset.description
        assert med_row["name"] in recall_preset.description
        assert hosp_name in recall_preset.description
        assert str(batch_row["expiry_date"]) in recall_preset.description
        assert batch_id in combined_preset.description


def test_resolve_recall_batch_fallback_when_data_missing_or_empty() -> None:
    """Missing, empty, or non-matching tables trigger safe medicine-level fallback presets."""
    assert resolve_recall_batch(None) is None
    assert resolve_recall_batch(pd.DataFrame()) is None

    empty_batches = pd.DataFrame(
        columns=["batch_id", "hospital_id", "medicine_id", "quantity", "expiry_date"]
    )
    medicines_df = pd.DataFrame([{"medicine_id": "MED-001", "name": "Insulin", "unit": "vials"}])
    presets = build_demo_presets(batches_df=empty_batches, medicines_df=medicines_df)
    recall_preset = presets[3]

    assert recall_preset.scenario.recalled_batch_id is None
    assert recall_preset.scenario.recalled_medicine_id == "MED-001"
    assert "no specific batch resolved" in recall_preset.description.lower()

    # Completely empty medicine & batch tables fall back cleanly to no recall
    no_data_presets = build_demo_presets(batches_df=empty_batches, medicines_df=pd.DataFrame())
    assert no_data_presets[3].scenario.recalled_batch_id is None
    assert no_data_presets[3].scenario.recalled_medicine_id is None
    assert "no recall batch available" in no_data_presets[3].description.lower()

    # Module-level static fallback remains valid
    assert len(DEMO_PRESETS) == 5


def test_apply_expired_batch_demo_preview_is_non_destructive(tmp_path: Path) -> None:
    """In-memory expired batch preview never mutates input DataFrames and flags EXPIRED properly."""
    test_db = tmp_path / "expired_preview.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    hospitals_df = fetch_table_df("hospitals", test_db)
    medicines_df = fetch_table_df("medicines", test_db)
    batches_df = fetch_table_df("inventory_batches", test_db)
    consumption_df = fetch_table_df("daily_consumption", test_db)
    original_snapshot = batches_df.copy(deep=True)

    preview_batches, injected_id = apply_expired_batch_demo_preview(batches_df, TEST_SIM_DATE)
    assert injected_id == DEMO_EXPIRED_BATCH_ID
    assert len(preview_batches) == len(original_snapshot) + 1
    assert batches_df.equals(original_snapshot)

    forecasts_df = compute_demand_forecasts(consumption_df, hospitals_df, medicines_df, TEST_SIM_DATE)
    expiry_df = compute_expiry_risks(preview_batches, forecasts_df, hospitals_df, medicines_df, TEST_SIM_DATE)
    exp_row = expiry_df[expiry_df["batch_id"] == DEMO_EXPIRED_BATCH_ID].iloc[0]
    assert exp_row["expiry_status"] == "EXPIRED"
    assert exp_row["usable_quantity"] == 0
    assert exp_row["potential_wastage_units"] == 50.0

    stockout_df = compute_stockout_risks(preview_batches, forecasts_df, hospitals_df, medicines_df, TEST_SIM_DATE)
    assert stockout_df["expired_stock"].sum() == 50

    # If an expired batch already exists, no extra batch should be injected
    already_expired = preview_batches.copy()
    unchanged_copy, second_injected = apply_expired_batch_demo_preview(already_expired, TEST_SIM_DATE)
    assert second_injected is None
    assert len(unchanged_copy) == len(already_expired)

    # Works safely on empty input
    empty_out, empty_id = apply_expired_batch_demo_preview(pd.DataFrame(), TEST_SIM_DATE)
    assert empty_out.empty
    assert empty_id is None


def test_style_status_columns_handles_known_missing_and_empty() -> None:
    """Semantic status styler returns Styler for valid columns and DataFrame otherwise."""
    df = pd.DataFrame([{"risk_level": "CRITICAL", "other": 1}, {"risk_level": "HEALTHY", "other": 2}])
    styled = style_status_columns(df, ["risk_level", "missing_col"])
    assert isinstance(styled, pd.io.formats.style.Styler)
    assert "background-color: #fee2e2" in styled.to_html()

    # Empty DF and non-matching columns return raw DataFrame safely
    assert isinstance(style_status_columns(pd.DataFrame(), ["risk_level"]), pd.DataFrame)
    assert isinstance(style_status_columns(df, ["does_not_exist"]), pd.DataFrame)


def test_resolve_recall_batch_skips_expired_when_valid_exists() -> None:
    """When both expired and non-expired batches exist, recall prefers non-expired stock."""
    batches_df = pd.DataFrame(
        [
            {
                "batch_id": "B-OLD-EXP",
                "hospital_id": "HOSP-002",
                "medicine_id": "MED-001",
                "quantity": 100,
                "expiry_date": (TEST_SIM_DATE - timedelta(days=5)).isoformat(),
            },
            {
                "batch_id": "B-VALID",
                "hospital_id": "HOSP-002",
                "medicine_id": "MED-001",
                "quantity": 80,
                "expiry_date": (TEST_SIM_DATE + timedelta(days=20)).isoformat(),
            },
        ]
    )
    resolved = resolve_recall_batch(batches_df, simulation_date=TEST_SIM_DATE)
    assert resolved is not None
    assert resolved["batch_id"] == "B-VALID"

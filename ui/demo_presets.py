"""Predefined hackathon demo presets and consistent UI status styling helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from src.crisis_simulator import CrisisScenario


@dataclass(frozen=True)
class DemoPreset:
    """Named scenario preset for quick hackathon walkthroughs."""

    name: str
    description: str
    scenario: CrisisScenario


DEFAULT_RECALL_MEDICINE_ID: str = "MED-001"
DEFAULT_RECALL_HOSPITAL_ID: str = "HOSP-002"
DEMO_EXPIRED_BATCH_ID: str = "BAT-DEMO-EXP"


def resolve_recall_batch(
    batches_df: pd.DataFrame | None,
    medicines_df: pd.DataFrame | None = None,
    hospitals_df: pd.DataFrame | None = None,
    medicine_id: str = DEFAULT_RECALL_MEDICINE_ID,
    preferred_hospital_id: str = DEFAULT_RECALL_HOSPITAL_ID,
    simulation_date: date | None = None,
) -> dict[str, Any] | None:
    """Dynamically pick a deterministic recall target batch from current seeded data.

    Prefers non-expired, positive-quantity batches of ``medicine_id`` at
    ``preferred_hospital_id`` (earliest-expiring first), falling back to any
    hospital holding that medicine. Returns ``None`` if no matching batch exists.
    """
    if batches_df is None or batches_df.empty:
        return None

    required_cols = {"batch_id", "hospital_id", "medicine_id", "quantity", "expiry_date"}
    if not required_cols.issubset(batches_df.columns):
        return None

    candidates = batches_df[
        (batches_df["medicine_id"] == medicine_id) & (batches_df["quantity"] > 0)
    ].copy()
    if candidates.empty:
        return None

    if simulation_date is not None:
        exp_dates = pd.to_datetime(candidates["expiry_date"]).dt.date
        non_expired = candidates[exp_dates >= simulation_date]
        if not non_expired.empty:
            candidates = non_expired

    preferred = candidates[candidates["hospital_id"] == preferred_hospital_id]
    if not preferred.empty:
        candidates = preferred

    candidates = candidates.sort_values(
        ["expiry_date", "quantity", "batch_id"],
        ascending=[True, False, True],
    )
    row = candidates.iloc[0]

    hosp_id = str(row["hospital_id"])
    med_id = str(row["medicine_id"])
    hosp_name = hosp_id
    if hospitals_df is not None and not hospitals_df.empty and {"hospital_id", "name"}.issubset(hospitals_df.columns):
        hosp_match = hospitals_df.loc[hospitals_df["hospital_id"] == hosp_id, "name"]
        if not hosp_match.empty:
            hosp_name = str(hosp_match.iloc[0])

    med_name = med_id
    med_unit = "units"
    if medicines_df is not None and not medicines_df.empty and {"medicine_id", "name"}.issubset(medicines_df.columns):
        med_match = medicines_df.loc[medicines_df["medicine_id"] == med_id]
        if not med_match.empty:
            med_name = str(med_match.iloc[0]["name"])
            if "unit" in med_match.columns:
                med_unit = str(med_match.iloc[0]["unit"])

    return {
        "batch_id": str(row["batch_id"]),
        "hospital_id": hosp_id,
        "hospital_name": hosp_name,
        "medicine_id": med_id,
        "medicine_name": med_name,
        "quantity": int(row["quantity"]),
        "unit": med_unit,
        "expiry_date": str(row["expiry_date"]),
    }


def build_demo_presets(
    batches_df: pd.DataFrame | None = None,
    medicines_df: pd.DataFrame | None = None,
    hospitals_df: pd.DataFrame | None = None,
    simulation_date: date | None = None,
    recall_medicine_id: str = DEFAULT_RECALL_MEDICINE_ID,
    preferred_hospital_id: str = DEFAULT_RECALL_HOSPITAL_ID,
) -> tuple[DemoPreset, ...]:
    """Build demo presets with recall targets resolved dynamically from loaded data."""
    recall_target = resolve_recall_batch(
        batches_df=batches_df,
        medicines_df=medicines_df,
        hospitals_df=hospitals_df,
        medicine_id=recall_medicine_id,
        preferred_hospital_id=preferred_hospital_id,
        simulation_date=simulation_date,
    )

    if recall_target is not None:
        recall_med_id: str | None = str(recall_target["medicine_id"])
        recall_batch_id: str | None = str(recall_target["batch_id"])
        recall_desc = (
            f"Quarantines {recall_target['medicine_name']} batch {recall_batch_id} "
            f"({recall_target['quantity']} {recall_target['unit']} at {recall_target['hospital_name']}, "
            f"exp {recall_target['expiry_date']})."
        )
        combined_recall_label = f"{recall_batch_id} recall"
    else:
        recall_med_id = None
        if medicines_df is not None and not medicines_df.empty and "medicine_id" in medicines_df.columns:
            if recall_medicine_id in set(medicines_df["medicine_id"].tolist()):
                recall_med_id = recall_medicine_id
            else:
                recall_med_id = str(medicines_df["medicine_id"].iloc[0])
        elif batches_df is None:
            # Static module-level fallback before DB frames are loaded
            recall_med_id = recall_medicine_id

        recall_batch_id = None
        if recall_med_id is not None:
            recall_desc = (
                f"Simulates a medicine-wide recall of {recall_med_id} "
                "(no specific batch resolved from current data)."
            )
            combined_recall_label = f"{recall_med_id} recall"
        else:
            recall_desc = "No recall batch available in the current dataset; runs baseline stock state."
            combined_recall_label = "no recall available"

    return (
        DemoPreset(
            name="1. Normal Operations",
            description="Baseline 30-day simulated network state with no crisis stressors.",
            scenario=CrisisScenario(
                demand_surge_pct=0.0,
                delivery_delay_days=0.0,
                surge_medicine_id=None,
                recalled_medicine_id=None,
                recalled_batch_id=None,
            ),
        ),
        DemoPreset(
            name="2. Demand Surge",
            description="Network-wide +60% consumption spike simulating a regional emergency surge.",
            scenario=CrisisScenario(
                demand_surge_pct=60.0,
                delivery_delay_days=0.0,
                surge_medicine_id=None,
                recalled_medicine_id=None,
                recalled_batch_id=None,
            ),
        ),
        DemoPreset(
            name="3. Delivery Disruption",
            description="Severe +2.0 day (+48h) transport & supplier delay blocking late routes.",
            scenario=CrisisScenario(
                demand_surge_pct=0.0,
                delivery_delay_days=2.0,
                surge_medicine_id=None,
                recalled_medicine_id=None,
                recalled_batch_id=None,
            ),
        ),
        DemoPreset(
            name="4. Medicine Recall",
            description=recall_desc,
            scenario=CrisisScenario(
                demand_surge_pct=0.0,
                delivery_delay_days=0.0,
                surge_medicine_id=None,
                recalled_medicine_id=recall_med_id,
                recalled_batch_id=recall_batch_id,
            ),
        ),
        DemoPreset(
            name="5. Combined Crisis",
            description=(
                f"Simultaneous +50% demand surge, +2.0 day delivery delay, and {combined_recall_label}."
            ),
            scenario=CrisisScenario(
                demand_surge_pct=50.0,
                delivery_delay_days=2.0,
                surge_medicine_id=None,
                recalled_medicine_id=recall_med_id,
                recalled_batch_id=recall_batch_id,
            ),
        ),
    )


def apply_expired_batch_demo_preview(
    batches_df: pd.DataFrame,
    simulation_date: date,
    preview_quantity: int = 50,
) -> tuple[pd.DataFrame, str | None]:
    """Return an in-memory copy of ``batches_df`` guaranteed to show an expired batch.

    Never mutates the input DataFrame or SQLite database. If an expired batch is
    already present for ``simulation_date``, returns a copy unchanged with ``None``
    as the injected batch ID.
    """
    sim_copy = batches_df.copy()
    if sim_copy.empty:
        return sim_copy, None

    exp_dates = pd.to_datetime(sim_copy["expiry_date"]).dt.date
    if (exp_dates < simulation_date).any():
        return sim_copy, None

    template_row = sim_copy.sort_values(["expiry_date", "batch_id"]).iloc[0].to_dict()
    expired_date = simulation_date - timedelta(days=2)
    received_date = expired_date - timedelta(days=180)

    demo_row = {
        **template_row,
        "batch_id": DEMO_EXPIRED_BATCH_ID,
        "lot_number": "LOT-DEMO-EXP-001",
        "quantity": int(preview_quantity),
        "received_date": received_date.isoformat(),
        "expiry_date": expired_date.isoformat(),
    }
    return pd.concat([sim_copy, pd.DataFrame([demo_row])], ignore_index=True), DEMO_EXPIRED_BATCH_ID


# Static fallback presets for callers that do not pass live database tables
DEMO_PRESETS: tuple[DemoPreset, ...] = build_demo_presets()
DEMO_PRESET_MAP: dict[str, DemoPreset] = {preset.name: preset for preset in DEMO_PRESETS}

# Consistent semantic colors across charts and tables
STATUS_BADGE_STYLES: dict[str, str] = {
    "CRITICAL": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
    "EXPIRED": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
    "CRITICAL_EXPIRY": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
    "UNCOVERED": "background-color: #fee2e2; color: #991b1b; font-weight: 600;",
    "HIGH": "background-color: #ffedd5; color: #9a3412; font-weight: 600;",
    "NEAR_EXPIRY": "background-color: #ffedd5; color: #9a3412; font-weight: 600;",
    "PARTIALLY_COVERED": "background-color: #fef3c7; color: #92400e; font-weight: 600;",
    "MODERATE": "background-color: #fef3c7; color: #92400e; font-weight: 600;",
    "WATCH_WASTAGE": "background-color: #fef3c7; color: #92400e; font-weight: 600;",
    "HEALTHY": "background-color: #dcfce7; color: #166534; font-weight: 600;",
    "SAFE": "background-color: #dcfce7; color: #166534; font-weight: 600;",
    "FULLY_COVERED": "background-color: #dcfce7; color: #166534; font-weight: 600;",
    "PROPOSED": "background-color: #dbeafe; color: #1e40af; font-weight: 600;",
}


def _style_status_cell(val: object) -> str:
    """Return CSS style string for known operational status tokens."""
    return STATUS_BADGE_STYLES.get(str(val), "")


def style_status_columns(df: pd.DataFrame, columns: list[str]) -> pd.io.formats.style.Styler | pd.DataFrame:
    """Apply consistent semantic colors to status columns when present."""
    present = [col for col in columns if col in df.columns]
    if not present or df.empty:
        return df
    return df.style.map(_style_status_cell, subset=present)

"""Predefined hackathon demo presets and consistent UI status styling helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.crisis_simulator import CrisisScenario


@dataclass(frozen=True)
class DemoPreset:
    """Named scenario preset for quick hackathon walkthroughs."""

    name: str
    description: str
    scenario: CrisisScenario


DEMO_PRESETS: tuple[DemoPreset, ...] = (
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
        description="Quarantines Insulin Glargine batch BAT-0019 (340 vials at St. Jude Regional).",
        scenario=CrisisScenario(
            demand_surge_pct=0.0,
            delivery_delay_days=0.0,
            surge_medicine_id=None,
            recalled_medicine_id="MED-001",
            recalled_batch_id="BAT-0019",
        ),
    ),
    DemoPreset(
        name="5. Combined Crisis",
        description="Simultaneous +50% demand surge, +2.0 day delivery delay, and BAT-0019 recall.",
        scenario=CrisisScenario(
            demand_surge_pct=50.0,
            delivery_delay_days=2.0,
            surge_medicine_id=None,
            recalled_medicine_id="MED-001",
            recalled_batch_id="BAT-0019",
        ),
    ),
)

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

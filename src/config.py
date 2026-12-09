"""Central configuration and default thresholds for MediSentinel AI."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

# Project directories (resolved relative to repository root for Windows & cloud portability)
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
DEFAULT_DB_PATH: Path = DATA_DIR / "medisentinel.db"


def get_default_simulation_date() -> date:
    """Return configurable simulation date from env var or default hackathon date."""
    raw_date = os.getenv("MEDISENTINEL_SIM_DATE", "").strip()
    if raw_date:
        return date.fromisoformat(raw_date)
    return date(2026, 12, 9)


def get_default_random_seed() -> int:
    """Return configurable random seed from env var or default fixed seed."""
    raw_seed = os.getenv("MEDISENTINEL_RANDOM_SEED", "").strip()
    if raw_seed:
        return int(raw_seed)
    return 42


DEFAULT_SIMULATION_DATE: date = get_default_simulation_date()
DEFAULT_RANDOM_SEED: int = get_default_random_seed()
DEFAULT_HISTORY_DAYS: int = 30

# Operational risk thresholds (used in Phase 1 health preview & Phase 2 analytics)
NEAR_EXPIRY_DAYS: int = 30
CRITICAL_EXPIRY_DAYS: int = 14
CRITICAL_SHORTAGE_DAYS: float = 3.0
HIGH_SHORTAGE_DAYS: float = 7.0
MODERATE_SHORTAGE_DAYS: float = 14.0
SURPLUS_DAYS_THRESHOLD: float = 21.0

# Phase 2 forecasting defaults
FORECAST_RECENT_WINDOW_DAYS: int = 7
FORECAST_HORIZON_DAYS: int = 14
FORECAST_RECENT_WEIGHT: float = 0.60
FORECAST_TREND_THRESHOLD_PCT: float = 10.0

# Phase 3 redistribution & procurement defaults
DEFAULT_SAFETY_BUFFER_DAYS: int = 7
DEFAULT_RECEIVER_TARGET_DAYS: float = 14.0
DEFAULT_PROCUREMENT_HORIZON_DAYS: int = 14

# Phase 4 crisis simulation defaults
MAX_DEMAND_SURGE_PCT: int = 200
MAX_DELIVERY_DELAY_DAYS: float = 5.0

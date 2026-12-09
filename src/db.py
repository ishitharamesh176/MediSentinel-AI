"""SQLite database connection, schema management, and query helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.config import DEFAULT_DB_PATH

# Ordered from parent tables to child tables for clean creation;
# reversed during reset so foreign-key dependencies are respected.
ALL_TABLES: tuple[str, ...] = (
    "hospitals",
    "medicines",
    "suppliers",
    "transport_routes",
    "inventory_batches",
    "daily_consumption",
    "transfer_log",
)

SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS hospitals (
    hospital_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    region TEXT NOT NULL,
    facility_type TEXT NOT NULL,
    bed_capacity INTEGER NOT NULL CHECK (bed_capacity > 0),
    cold_chain_capable INTEGER NOT NULL CHECK (cold_chain_capable IN (0, 1)),
    consumption_profile TEXT NOT NULL,
    safety_buffer_days INTEGER NOT NULL DEFAULT 7 CHECK (safety_buffer_days >= 0)
);

CREATE TABLE IF NOT EXISTS medicines (
    medicine_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit TEXT NOT NULL,
    criticality TEXT NOT NULL CHECK (criticality IN ('CRITICAL', 'HIGH', 'STANDARD')),
    requires_cold_chain INTEGER NOT NULL CHECK (requires_cold_chain IN (0, 1)),
    unit_cost_usd REAL NOT NULL CHECK (unit_cost_usd >= 0),
    shelf_life_days INTEGER NOT NULL CHECK (shelf_life_days > 0)
);

CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    avg_lead_time_days INTEGER NOT NULL CHECK (avg_lead_time_days > 0),
    min_order_qty INTEGER NOT NULL CHECK (min_order_qty > 0),
    reliability_score REAL NOT NULL CHECK (reliability_score >= 0.0 AND reliability_score <= 1.0),
    cold_chain_certified INTEGER NOT NULL CHECK (cold_chain_certified IN (0, 1))
);

CREATE TABLE IF NOT EXISTS transport_routes (
    route_id TEXT PRIMARY KEY,
    origin_hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    destination_hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    distance_km REAL NOT NULL CHECK (distance_km > 0),
    transit_hours REAL NOT NULL CHECK (transit_hours > 0),
    cold_chain_supported INTEGER NOT NULL CHECK (cold_chain_supported IN (0, 1)),
    transfer_cost_per_unit REAL NOT NULL CHECK (transfer_cost_per_unit >= 0),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    CHECK (origin_hospital_id != destination_hospital_id),
    UNIQUE (origin_hospital_id, destination_hospital_id)
);

CREATE TABLE IF NOT EXISTS inventory_batches (
    batch_id TEXT PRIMARY KEY,
    hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    medicine_id TEXT NOT NULL REFERENCES medicines(medicine_id),
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id),
    lot_number TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity >= 0),
    received_date TEXT NOT NULL,
    expiry_date TEXT NOT NULL,
    unit_cost_usd REAL NOT NULL CHECK (unit_cost_usd >= 0)
);

CREATE TABLE IF NOT EXISTS daily_consumption (
    consumption_id INTEGER PRIMARY KEY AUTOINCREMENT,
    hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    medicine_id TEXT NOT NULL REFERENCES medicines(medicine_id),
    consumption_date TEXT NOT NULL,
    units_used INTEGER NOT NULL CHECK (units_used >= 0),
    UNIQUE (hospital_id, medicine_id, consumption_date)
);

CREATE TABLE IF NOT EXISTS transfer_log (
    transfer_id TEXT PRIMARY KEY,
    medicine_id TEXT NOT NULL REFERENCES medicines(medicine_id),
    batch_id TEXT NOT NULL REFERENCES inventory_batches(batch_id),
    from_hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    to_hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    route_id TEXT REFERENCES transport_routes(route_id),
    status TEXT NOT NULL CHECK (status IN ('RECOMMENDED', 'APPROVED', 'IN_TRANSIT', 'COMPLETED', 'CANCELLED')),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (from_hospital_id != to_hospital_id)
);
"""


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and automatic commit/rollback."""
    resolved_path = Path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create all MediSentinel AI tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def reset_schema(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Safely drop and recreate all tables so resets never leave duplicate or stale rows."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        for table in reversed(ALL_TABLES):
            conn.execute(f"DROP TABLE IF EXISTS {table};")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)


def fetch_table_df(table_name: str, db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return an entire validated table as a Pandas DataFrame."""
    if table_name not in ALL_TABLES:
        raise ValueError(f"Unsupported table name: {table_name!r}")
    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name};", conn)


def fetch_table_counts(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return row counts for all seven core SQLite tables."""
    resolved_path = Path(db_path)
    if not resolved_path.exists():
        return {table: 0 for table in ALL_TABLES}

    counts: dict[str, int] = {}
    with get_connection(resolved_path) as conn:
        existing = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        for table in ALL_TABLES:
            if table in existing:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table};").fetchone()
                counts[table] = int(row["cnt"]) if row else 0
            else:
                counts[table] = 0
    return counts


def database_has_data(db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    """Return True when the database file exists and has seeded core tables."""
    counts = fetch_table_counts(db_path)
    return all(
        counts[table] > 0
        for table in (
            "hospitals",
            "medicines",
            "suppliers",
            "transport_routes",
            "inventory_batches",
            "daily_consumption",
        )
    )

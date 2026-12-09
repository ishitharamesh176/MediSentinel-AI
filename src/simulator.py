"""Deterministic synthetic supply-chain data generator for MediSentinel AI.

Generates simulated hospital, medicine, supplier, transport route, batch inventory,
daily consumption, and transfer log records. Contains zero patient data.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SIMULATION_DATE,
    NEAR_EXPIRY_DAYS,
    SURPLUS_DAYS_THRESHOLD,
)
from src.db import database_has_data, fetch_table_counts, get_connection, reset_schema


HOSPITALS_SEED: list[dict[str, Any]] = [
    {
        "hospital_id": "HOSP-001",
        "name": "Metro General Trauma Center",
        "city": "Northgate",
        "region": "Metro North",
        "facility_type": "Tertiary Trauma Hub",
        "bed_capacity": 650,
        "cold_chain_capable": 1,
        "consumption_profile": "high_surge",
        "safety_buffer_days": 7,
    },
    {
        "hospital_id": "HOSP-002",
        "name": "St. Jude Regional Medical",
        "city": "Centralia",
        "region": "Central Metro",
        "facility_type": "Regional General",
        "bed_capacity": 480,
        "cold_chain_capable": 1,
        "consumption_profile": "steady_high",
        "safety_buffer_days": 7,
    },
    {
        "hospital_id": "HOSP-003",
        "name": "Valley Rural Health Clinic",
        "city": "Oakridge",
        "region": "East Valley",
        "facility_type": "Rural Community Clinic",
        "bed_capacity": 65,
        "cold_chain_capable": 1,
        "consumption_profile": "low_rural",
        "safety_buffer_days": 10,
    },
    {
        "hospital_id": "HOSP-004",
        "name": "Sunrise Maternal & Pediatric",
        "city": "Westfield",
        "region": "Metro West",
        "facility_type": "Maternal & Pediatric",
        "bed_capacity": 240,
        "cold_chain_capable": 1,
        "consumption_profile": "specialty_pediatric",
        "safety_buffer_days": 7,
    },
    {
        "hospital_id": "HOSP-005",
        "name": "Harbor District Teaching Hospital",
        "city": "Portview",
        "region": "Coastal South",
        "facility_type": "District Teaching",
        "bed_capacity": 360,
        "cold_chain_capable": 1,
        "consumption_profile": "moderate_variable",
        "safety_buffer_days": 7,
    },
]

MEDICINES_SEED: list[dict[str, Any]] = [
    {
        "medicine_id": "MED-001",
        "name": "Insulin Glargine 100U/mL",
        "category": "Endocrine",
        "unit": "vials",
        "criticality": "CRITICAL",
        "requires_cold_chain": 1,
        "unit_cost_usd": 24.50,
        "shelf_life_days": 365,
    },
    {
        "medicine_id": "MED-002",
        "name": "Normal Saline 0.9% 1L",
        "category": "IV Fluid",
        "unit": "bags",
        "criticality": "CRITICAL",
        "requires_cold_chain": 0,
        "unit_cost_usd": 3.20,
        "shelf_life_days": 540,
    },
    {
        "medicine_id": "MED-003",
        "name": "Epinephrine Auto-Injector 0.3mg",
        "category": "Emergency",
        "unit": "pens",
        "criticality": "CRITICAL",
        "requires_cold_chain": 0,
        "unit_cost_usd": 68.00,
        "shelf_life_days": 365,
    },
    {
        "medicine_id": "MED-004",
        "name": "Amoxicillin 500mg",
        "category": "Antibiotic",
        "unit": "packs",
        "criticality": "HIGH",
        "requires_cold_chain": 0,
        "unit_cost_usd": 7.80,
        "shelf_life_days": 450,
    },
    {
        "medicine_id": "MED-005",
        "name": "Ceftriaxone 1g IV",
        "category": "Antibiotic",
        "unit": "vials",
        "criticality": "CRITICAL",
        "requires_cold_chain": 0,
        "unit_cost_usd": 11.40,
        "shelf_life_days": 365,
    },
    {
        "medicine_id": "MED-006",
        "name": "Oxytocin 10IU/mL",
        "category": "Maternal Care",
        "unit": "ampoules",
        "criticality": "CRITICAL",
        "requires_cold_chain": 1,
        "unit_cost_usd": 5.60,
        "shelf_life_days": 300,
    },
    {
        "medicine_id": "MED-007",
        "name": "Paracetamol 1g IV",
        "category": "Analgesic",
        "unit": "vials",
        "criticality": "STANDARD",
        "requires_cold_chain": 0,
        "unit_cost_usd": 4.10,
        "shelf_life_days": 720,
    },
    {
        "medicine_id": "MED-008",
        "name": "Salbutamol 100mcg Inhaler",
        "category": "Respiratory",
        "unit": "inhalers",
        "criticality": "HIGH",
        "requires_cold_chain": 0,
        "unit_cost_usd": 9.50,
        "shelf_life_days": 540,
    },
    {
        "medicine_id": "MED-009",
        "name": "Heparin Sodium 5000IU",
        "category": "Cardiovascular",
        "unit": "vials",
        "criticality": "HIGH",
        "requires_cold_chain": 0,
        "unit_cost_usd": 14.20,
        "shelf_life_days": 365,
    },
    {
        "medicine_id": "MED-010",
        "name": "Ondansetron 4mg/2mL",
        "category": "Supportive Care",
        "unit": "ampoules",
        "criticality": "STANDARD",
        "requires_cold_chain": 0,
        "unit_cost_usd": 3.90,
        "shelf_life_days": 540,
    },
]

SUPPLIERS_SEED: list[dict[str, Any]] = [
    {
        "supplier_id": "SUP-001",
        "name": "MedCore Cold Logistics",
        "region": "Central Metro",
        "avg_lead_time_days": 4,
        "min_order_qty": 50,
        "reliability_score": 0.96,
        "cold_chain_certified": 1,
    },
    {
        "supplier_id": "SUP-002",
        "name": "Apex Pharma Distributors",
        "region": "Metro North",
        "avg_lead_time_days": 3,
        "min_order_qty": 100,
        "reliability_score": 0.93,
        "cold_chain_certified": 1,
    },
    {
        "supplier_id": "SUP-003",
        "name": "Heartland Generics Co.",
        "region": "East Valley",
        "avg_lead_time_days": 6,
        "min_order_qty": 150,
        "reliability_score": 0.89,
        "cold_chain_certified": 0,
    },
    {
        "supplier_id": "SUP-004",
        "name": "Coastal BioSupply Ltd.",
        "region": "Coastal South",
        "avg_lead_time_days": 5,
        "min_order_qty": 80,
        "reliability_score": 0.91,
        "cold_chain_certified": 1,
    },
]

# Base daily usage multipliers by medicine so high-volume fluids/analgesics scale above specialty vials
MEDICINE_BASE_DEMAND: dict[str, float] = {
    "MED-001": 18.0,
    "MED-002": 55.0,
    "MED-003": 8.0,
    "MED-004": 28.0,
    "MED-005": 22.0,
    "MED-006": 10.0,
    "MED-007": 40.0,
    "MED-008": 16.0,
    "MED-009": 15.0,
    "MED-010": 20.0,
}

# Scenario overrides guarantee rich, realistic test cases for shortage, surplus, and near-expiry
SHORTAGE_SCENARIOS: dict[tuple[str, str], float] = {
    ("HOSP-001", "MED-001"): 1.6,  # Trauma hub critical Insulin shortage (~1.6 days cover)
    ("HOSP-001", "MED-005"): 2.0,  # Trauma hub Ceftriaxone shortage (~2.0 days cover)
    ("HOSP-003", "MED-003"): 2.2,  # Rural clinic Epinephrine shortage (~2.2 days cover)
}

SURPLUS_SCENARIOS: dict[tuple[str, str], float] = {
    ("HOSP-002", "MED-001"): 48.0,  # Regional hub holds 48 days of Insulin (transferable surplus)
    ("HOSP-002", "MED-005"): 44.0,  # Regional hub holds 44 days of Ceftriaxone (transferable surplus)
    ("HOSP-005", "MED-003"): 42.0,  # Harbor hospital holds 42 days of Epinephrine (transferable surplus)
}

NEAR_EXPIRY_SCENARIOS: dict[tuple[str, str], int] = {
    ("HOSP-002", "MED-004"): 11,  # Expiring in 11 days
    ("HOSP-004", "MED-001"): 16,  # Expiring in 16 days
    ("HOSP-005", "MED-002"): 8,   # Expiring in 8 days
}


def _build_transport_routes() -> list[dict[str, Any]]:
    """Build deterministic directed transport routes between all five hospitals."""
    # Pairwise base distances (km) between hospitals
    pair_distances: dict[tuple[str, str], float] = {
        ("HOSP-001", "HOSP-002"): 24.0,
        ("HOSP-001", "HOSP-003"): 112.0,
        ("HOSP-001", "HOSP-004"): 38.0,
        ("HOSP-001", "HOSP-005"): 64.0,
        ("HOSP-002", "HOSP-003"): 95.0,
        ("HOSP-002", "HOSP-004"): 29.0,
        ("HOSP-002", "HOSP-005"): 52.0,
        ("HOSP-003", "HOSP-004"): 124.0,
        ("HOSP-003", "HOSP-005"): 145.0,
        ("HOSP-004", "HOSP-005"): 47.0,
    }

    routes: list[dict[str, Any]] = []
    route_idx = 1
    for (hosp_a, hosp_b), distance in sorted(pair_distances.items()):
        for origin, destination in ((hosp_a, hosp_b), (hosp_b, hosp_a)):
            transit_hours = round(max(0.6, distance / 42.0 + 0.3), 1)
            transfer_cost = round(0.15 + (distance * 0.008), 2)
            # All direct routes support cold-chain vans except the longest rural mountain leg
            cold_supported = 0 if {origin, destination} == {"HOSP-003", "HOSP-005"} else 1
            routes.append(
                {
                    "route_id": f"RTE-{route_idx:03d}",
                    "origin_hospital_id": origin,
                    "destination_hospital_id": destination,
                    "distance_km": distance,
                    "transit_hours": transit_hours,
                    "cold_chain_supported": cold_supported,
                    "transfer_cost_per_unit": transfer_cost,
                    "is_active": 1,
                }
            )
            route_idx += 1
    return routes


def _compute_daily_units(
    profile: str,
    medicine_id: str,
    day_offset: int,
    history_days: int,
    current_date: date,
    rng: np.random.Generator,
) -> int:
    """Calculate realistic synthetic daily usage for one hospital-medicine-day."""
    base = MEDICINE_BASE_DEMAND[medicine_id]
    weekday = current_date.weekday()  # 0=Mon .. 6=Sun

    if profile == "high_surge":
        # Busy trauma hub: high baseline, weekday boost, occasional emergency spikes
        med_num = int(medicine_id.split("-")[1])
        scale = 1.45 * (1.15 if weekday < 5 else 0.85)
        if (day_offset + med_num % 5) % 9 == 0:
            scale *= 1.55
        mean_val = base * scale
        noise = rng.normal(0.0, max(1.5, mean_val * 0.18))
        return max(1, int(round(mean_val + noise)))

    if profile == "steady_high":
        # Regional hub: steady predictable consumption
        mean_val = base * 1.10
        noise = rng.normal(0.0, max(1.0, mean_val * 0.08))
        return max(1, int(round(mean_val + noise)))

    if profile == "low_rural":
        # Rural clinic: low volume, occasional zero-demand days for non-fluids
        mean_val = max(1.5, base * 0.22)
        if medicine_id != "MED-002" and rng.random() < 0.20:
            return 0
        return int(rng.poisson(mean_val))

    if profile == "specialty_pediatric":
        # Maternal & pediatric center: elevated demand on Oxytocin, Amoxicillin, Salbutamol, Ondansetron
        specialty_boost = {
            "MED-006": 2.20,
            "MED-004": 1.35,
            "MED-008": 1.65,
            "MED-010": 1.45,
            "MED-009": 0.35,
        }.get(medicine_id, 0.70)
        mean_val = base * specialty_boost
        noise = rng.normal(0.0, max(1.0, mean_val * 0.15))
        return max(0, int(round(mean_val + noise)))

    # moderate_variable: upward demand ramp in the most recent 10 days
    ramp = 1.35 if day_offset >= max(0, history_days - 10) else 0.90
    mean_val = base * ramp
    noise = rng.normal(0.0, max(1.2, mean_val * 0.16))
    return max(1, int(round(mean_val + noise)))


def _select_supplier_id(medicine: dict[str, Any], rng: np.random.Generator) -> str:
    """Pick a valid supplier matching cold-chain requirements when needed."""
    if medicine["requires_cold_chain"] == 1:
        eligible = [s["supplier_id"] for s in SUPPLIERS_SEED if s["cold_chain_certified"] == 1]
    else:
        eligible = [s["supplier_id"] for s in SUPPLIERS_SEED]
    return str(rng.choice(eligible))


def _generate_daily_consumption(
    simulation_date: date,
    history_days: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Generate daily consumption rows for every hospital-medicine pair across the history window."""
    start_date = simulation_date - timedelta(days=history_days - 1)
    records: list[dict[str, Any]] = []

    for hospital in HOSPITALS_SEED:
        for medicine in MEDICINES_SEED:
            for day_offset in range(history_days):
                current_date = start_date + timedelta(days=day_offset)
                units_used = _compute_daily_units(
                    profile=hospital["consumption_profile"],
                    medicine_id=medicine["medicine_id"],
                    day_offset=day_offset,
                    history_days=history_days,
                    current_date=current_date,
                    rng=rng,
                )
                records.append(
                    {
                        "hospital_id": hospital["hospital_id"],
                        "medicine_id": medicine["medicine_id"],
                        "consumption_date": current_date.isoformat(),
                        "units_used": units_used,
                    }
                )
    return records


def _generate_inventory_batches(
    simulation_date: date,
    consumption_rows: list[dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Generate FEFO-ready inventory batches calibrated against each facility's usage."""
    consumption_df = pd.DataFrame(consumption_rows)
    avg_usage_map: dict[tuple[str, str], float] = (
        consumption_df.groupby(["hospital_id", "medicine_id"])["units_used"]
        .mean()
        .to_dict()
    )

    batches: list[dict[str, Any]] = []
    batch_counter = 1

    for hospital in HOSPITALS_SEED:
        hosp_id = hospital["hospital_id"]
        for medicine in MEDICINES_SEED:
            med_id = medicine["medicine_id"]
            key = (hosp_id, med_id)
            avg_daily = max(1.0, float(avg_usage_map.get(key, 5.0)))
            supplier_id = _select_supplier_id(medicine, rng)

            if key in SHORTAGE_SCENARIOS:
                target_days = SHORTAGE_SCENARIOS[key]
                total_qty = max(2, int(round(avg_daily * target_days)))
                expiry_days = int(rng.integers(90, 210))
                batches.append(
                    _make_batch(
                        batch_counter=batch_counter,
                        hospital_id=hosp_id,
                        medicine=medicine,
                        supplier_id=supplier_id,
                        quantity=total_qty,
                        received_date=simulation_date - timedelta(days=int(rng.integers(15, 45))),
                        expiry_date=simulation_date + timedelta(days=expiry_days),
                    )
                )
                batch_counter += 1
                continue

            if key in SURPLUS_SCENARIOS:
                target_days = SURPLUS_SCENARIOS[key]
                total_qty = max(40, int(round(avg_daily * target_days)))
                # Split surplus across two batches with distinct expiry horizons
                older_qty = int(round(total_qty * 0.35))
                newer_qty = max(1, total_qty - older_qty)
                for qty, exp_days, rec_days in (
                    (older_qty, int(rng.integers(65, 110)), 40),
                    (newer_qty, int(rng.integers(180, 300)), 8),
                ):
                    batches.append(
                        _make_batch(
                            batch_counter=batch_counter,
                            hospital_id=hosp_id,
                            medicine=medicine,
                            supplier_id=supplier_id,
                            quantity=qty,
                            received_date=simulation_date - timedelta(days=rec_days),
                            expiry_date=simulation_date + timedelta(days=exp_days),
                        )
                    )
                    batch_counter += 1
                continue

            if key in NEAR_EXPIRY_SCENARIOS:
                days_to_expiry = NEAR_EXPIRY_SCENARIOS[key]
                near_exp_qty = max(25, int(round(avg_daily * 18)))
                fresh_qty = max(20, int(round(avg_daily * 14)))
                batches.append(
                    _make_batch(
                        batch_counter=batch_counter,
                        hospital_id=hosp_id,
                        medicine=medicine,
                        supplier_id=supplier_id,
                        quantity=near_exp_qty,
                        received_date=simulation_date - timedelta(days=max(60, medicine["shelf_life_days"] - days_to_expiry)),
                        expiry_date=simulation_date + timedelta(days=days_to_expiry),
                    )
                )
                batch_counter += 1
                batches.append(
                    _make_batch(
                        batch_counter=batch_counter,
                        hospital_id=hosp_id,
                        medicine=medicine,
                        supplier_id=supplier_id,
                        quantity=fresh_qty,
                        received_date=simulation_date - timedelta(days=7),
                        expiry_date=simulation_date + timedelta(days=int(rng.integers(160, 280))),
                    )
                )
                batch_counter += 1
                continue

            # Standard healthy stock: 12 to 20 days of cover across two batches
            target_days = float(rng.uniform(12.0, 20.0))
            total_qty = max(10, int(round(avg_daily * target_days)))
            batch_a_qty = max(1, int(round(total_qty * 0.45)))
            batch_b_qty = max(1, total_qty - batch_a_qty)
            batches.append(
                _make_batch(
                    batch_counter=batch_counter,
                    hospital_id=hosp_id,
                    medicine=medicine,
                    supplier_id=supplier_id,
                    quantity=batch_a_qty,
                    received_date=simulation_date - timedelta(days=int(rng.integers(25, 65))),
                    expiry_date=simulation_date + timedelta(days=int(rng.integers(75, 160))),
                )
            )
            batch_counter += 1
            batches.append(
                _make_batch(
                    batch_counter=batch_counter,
                    hospital_id=hosp_id,
                    medicine=medicine,
                    supplier_id=supplier_id,
                    quantity=batch_b_qty,
                    received_date=simulation_date - timedelta(days=int(rng.integers(3, 18))),
                    expiry_date=simulation_date + timedelta(days=int(rng.integers(180, 320))),
                )
            )
            batch_counter += 1

    return batches


def _make_batch(
    batch_counter: int,
    hospital_id: str,
    medicine: dict[str, Any],
    supplier_id: str,
    quantity: int,
    received_date: date,
    expiry_date: date,
) -> dict[str, Any]:
    """Create a normalized inventory batch dictionary."""
    med_num = medicine["medicine_id"].split("-")[1]
    return {
        "batch_id": f"BAT-{batch_counter:04d}",
        "hospital_id": hospital_id,
        "medicine_id": medicine["medicine_id"],
        "supplier_id": supplier_id,
        "lot_number": f"LOT-{med_num}-{received_date.strftime('%y%m')}-{batch_counter:03d}",
        "quantity": int(quantity),
        "received_date": received_date.isoformat(),
        "expiry_date": expiry_date.isoformat(),
        "unit_cost_usd": float(medicine["unit_cost_usd"]),
    }


def _generate_seed_transfers(
    simulation_date: date,
    batches: list[dict[str, Any]],
    routes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a small set of initial historical/pending transfer log entries."""
    route_lookup = {
        (r["origin_hospital_id"], r["destination_hospital_id"]): r["route_id"]
        for r in routes
    }

    def find_batch(hospital_id: str, medicine_id: str) -> str:
        for batch in batches:
            if batch["hospital_id"] == hospital_id and batch["medicine_id"] == medicine_id:
                return str(batch["batch_id"])
        raise ValueError(f"Missing seed batch for {hospital_id}/{medicine_id}")

    return [
        {
            "transfer_id": "TRF-0001",
            "medicine_id": "MED-002",
            "batch_id": find_batch("HOSP-002", "MED-002"),
            "from_hospital_id": "HOSP-002",
            "to_hospital_id": "HOSP-001",
            "quantity": 60,
            "route_id": route_lookup[("HOSP-002", "HOSP-001")],
            "status": "COMPLETED",
            "reason": "Routine trauma fluid rebalancing",
            "created_at": (simulation_date - timedelta(days=5)).isoformat(),
        },
        {
            "transfer_id": "TRF-0002",
            "medicine_id": "MED-004",
            "batch_id": find_batch("HOSP-002", "MED-004"),
            "from_hospital_id": "HOSP-002",
            "to_hospital_id": "HOSP-004",
            "quantity": 40,
            "route_id": route_lookup[("HOSP-002", "HOSP-004")],
            "status": "COMPLETED",
            "reason": "FEFO near-expiry redistribution",
            "created_at": (simulation_date - timedelta(days=2)).isoformat(),
        },
    ]


def generate_and_seed_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date | None = None,
    seed: int | None = None,
    history_days: int = DEFAULT_HISTORY_DAYS,
) -> dict[str, int]:
    """Reset the SQLite schema and populate a reproducible simulated dataset.

    Calling this function multiple times cleanly replaces all data with zero duplicates.
    """
    sim_date = simulation_date or DEFAULT_SIMULATION_DATE
    sim_seed = DEFAULT_RANDOM_SEED if seed is None else int(seed)
    rng = np.random.default_rng(sim_seed)

    routes = _build_transport_routes()
    consumption_rows = _generate_daily_consumption(sim_date, history_days, rng)
    batches = _generate_inventory_batches(sim_date, consumption_rows, rng)
    transfers = _generate_seed_transfers(sim_date, batches, routes)

    # Recreate schema first so reset is atomic and duplicate-free
    reset_schema(db_path)

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO hospitals (
                hospital_id, name, city, region, facility_type,
                bed_capacity, cold_chain_capable, consumption_profile, safety_buffer_days
            ) VALUES (
                :hospital_id, :name, :city, :region, :facility_type,
                :bed_capacity, :cold_chain_capable, :consumption_profile, :safety_buffer_days
            );
            """,
            HOSPITALS_SEED,
        )
        conn.executemany(
            """
            INSERT INTO medicines (
                medicine_id, name, category, unit, criticality,
                requires_cold_chain, unit_cost_usd, shelf_life_days
            ) VALUES (
                :medicine_id, :name, :category, :unit, :criticality,
                :requires_cold_chain, :unit_cost_usd, :shelf_life_days
            );
            """,
            MEDICINES_SEED,
        )
        conn.executemany(
            """
            INSERT INTO suppliers (
                supplier_id, name, region, avg_lead_time_days,
                min_order_qty, reliability_score, cold_chain_certified
            ) VALUES (
                :supplier_id, :name, :region, :avg_lead_time_days,
                :min_order_qty, :reliability_score, :cold_chain_certified
            );
            """,
            SUPPLIERS_SEED,
        )
        conn.executemany(
            """
            INSERT INTO transport_routes (
                route_id, origin_hospital_id, destination_hospital_id,
                distance_km, transit_hours, cold_chain_supported,
                transfer_cost_per_unit, is_active
            ) VALUES (
                :route_id, :origin_hospital_id, :destination_hospital_id,
                :distance_km, :transit_hours, :cold_chain_supported,
                :transfer_cost_per_unit, :is_active
            );
            """,
            routes,
        )
        conn.executemany(
            """
            INSERT INTO inventory_batches (
                batch_id, hospital_id, medicine_id, supplier_id,
                lot_number, quantity, received_date, expiry_date, unit_cost_usd
            ) VALUES (
                :batch_id, :hospital_id, :medicine_id, :supplier_id,
                :lot_number, :quantity, :received_date, :expiry_date, :unit_cost_usd
            );
            """,
            batches,
        )
        conn.executemany(
            """
            INSERT INTO daily_consumption (
                hospital_id, medicine_id, consumption_date, units_used
            ) VALUES (
                :hospital_id, :medicine_id, :consumption_date, :units_used
            );
            """,
            consumption_rows,
        )
        conn.executemany(
            """
            INSERT INTO transfer_log (
                transfer_id, medicine_id, batch_id, from_hospital_id,
                to_hospital_id, quantity, route_id, status, reason, created_at
            ) VALUES (
                :transfer_id, :medicine_id, :batch_id, :from_hospital_id,
                :to_hospital_id, :quantity, :route_id, :status, :reason, :created_at
            );
            """,
            transfers,
        )

    return fetch_table_counts(db_path)


def ensure_database_seeded(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date | None = None,
    seed: int | None = None,
    history_days: int = DEFAULT_HISTORY_DAYS,
) -> dict[str, int]:
    """Initialize and seed the database only if it does not yet contain data."""
    if not database_has_data(db_path):
        return generate_and_seed_database(
            db_path=db_path,
            simulation_date=simulation_date,
            seed=seed,
            history_days=history_days,
        )
    return fetch_table_counts(db_path)


def compute_phase1_health_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Calculate a deterministic Phase 1 data-health check directly from SQLite.

    Returns DataFrames summarizing stock cover (days), near-expiry batches, and
    facility consumption patterns so Phase 1 seeded scenarios can be verified.
    """
    sim_date = simulation_date or DEFAULT_SIMULATION_DATE
    with get_connection(db_path) as conn:
        hospitals = pd.read_sql_query("SELECT * FROM hospitals;", conn)
        medicines = pd.read_sql_query("SELECT * FROM medicines;", conn)
        batches = pd.read_sql_query("SELECT * FROM inventory_batches;", conn)
        consumption = pd.read_sql_query("SELECT * FROM daily_consumption;", conn)

    stock_by_pair = (
        batches.groupby(["hospital_id", "medicine_id"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "total_stock"})
    )
    usage_by_pair = (
        consumption.groupby(["hospital_id", "medicine_id"], as_index=False)["units_used"]
        .mean()
        .rename(columns={"units_used": "avg_daily_usage"})
    )

    cover_df = (
        stock_by_pair.merge(usage_by_pair, on=["hospital_id", "medicine_id"], how="inner")
        .merge(hospitals[["hospital_id", "name", "consumption_profile", "safety_buffer_days"]], on="hospital_id")
        .merge(medicines[["medicine_id", "name", "unit", "criticality"]], on="medicine_id", suffixes=("_hospital", "_medicine"))
    )
    cover_df["days_of_cover"] = np.where(
        cover_df["avg_daily_usage"] > 0,
        cover_df["total_stock"] / cover_df["avg_daily_usage"],
        np.inf,
    ).round(2)

    shortages_df = cover_df[cover_df["days_of_cover"] <= CRITICAL_SHORTAGE_DAYS].sort_values("days_of_cover")
    surplus_df = cover_df[cover_df["days_of_cover"] >= SURPLUS_DAYS_THRESHOLD].sort_values("days_of_cover", ascending=False)

    batches_df = batches.merge(
        hospitals[["hospital_id", "name"]], on="hospital_id"
    ).merge(
        medicines[["medicine_id", "name", "unit"]], on="medicine_id", suffixes=("_hospital", "_medicine")
    )
    batches_df["days_to_expiry"] = (
        pd.to_datetime(batches_df["expiry_date"]).dt.date - sim_date
    ).apply(lambda d: d.days)
    near_expiry_df = batches_df[batches_df["days_to_expiry"] <= NEAR_EXPIRY_DAYS].sort_values("days_to_expiry")

    facility_patterns_df = (
        consumption.merge(hospitals[["hospital_id", "name", "consumption_profile"]], on="hospital_id")
        .groupby(["hospital_id", "name", "consumption_profile"], as_index=False)["units_used"]
        .agg(mean_daily_units="mean", std_daily_units="std", max_daily_units="max")
        .round(2)
    )

    return {
        "cover": cover_df,
        "shortages": shortages_df,
        "surplus": surplus_df,
        "near_expiry": near_expiry_df,
        "facility_patterns": facility_patterns_df,
    }

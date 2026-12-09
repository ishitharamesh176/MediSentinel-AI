"""Batch expiry risk detection and FEFO (First Expiry, First Out) engine.

Evaluates every inventory batch in FEFO order against predicted daily demand to
estimate whether stock will be consumed before expiry, calculate potential wastage,
and exclude expired batches from usable stock.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.config import (
    CRITICAL_EXPIRY_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    NEAR_EXPIRY_DAYS,
)
from src.db import fetch_table_df
from src.forecasting import compute_demand_forecasts


EXPIRY_STATUS_ORDER: dict[str, int] = {
    "EXPIRED": 0,
    "CRITICAL_EXPIRY": 1,
    "NEAR_EXPIRY": 2,
    "WATCH_WASTAGE": 3,
    "SAFE": 4,
}


def _classify_expiry_status(
    days_to_expiry: int,
    potential_wastage_units: float,
    near_expiry_days: int = NEAR_EXPIRY_DAYS,
    critical_expiry_days: int = CRITICAL_EXPIRY_DAYS,
) -> str:
    """Classify a batch's expiry status from days remaining and projected wastage."""
    if days_to_expiry < 0:
        return "EXPIRED"
    if days_to_expiry <= critical_expiry_days or (
        days_to_expiry <= near_expiry_days and potential_wastage_units > 0
    ):
        return "CRITICAL_EXPIRY"
    if days_to_expiry <= near_expiry_days:
        return "NEAR_EXPIRY"
    if potential_wastage_units > 0:
        return "WATCH_WASTAGE"
    return "SAFE"


def compute_expiry_risks(
    batches_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    hospitals_df: pd.DataFrame | None = None,
    medicines_df: pd.DataFrame | None = None,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    near_expiry_days: int = NEAR_EXPIRY_DAYS,
    critical_expiry_days: int = CRITICAL_EXPIRY_DAYS,
) -> pd.DataFrame:
    """Evaluate batch-level expiry risks using FEFO consumption simulation.

    Batches with expiry_date < simulation_date are marked EXPIRED, receive
    usable_quantity = 0, and are never treated as usable stock. Non-expired
    batches for each (hospital_id, medicine_id) are processed in FEFO order
    (earliest expiry_date first) against predicted_daily_demand.
    """
    if near_expiry_days < critical_expiry_days or critical_expiry_days < 0:
        raise ValueError("Thresholds must satisfy 0 <= critical_expiry_days <= near_expiry_days.")

    if batches_df.empty:
        return pd.DataFrame(
            columns=[
                "batch_id",
                "hospital_id",
                "medicine_id",
                "lot_number",
                "quantity",
                "usable_quantity",
                "received_date",
                "expiry_date",
                "days_to_expiry",
                "is_expired",
                "is_near_expiry",
                "fefo_rank",
                "predicted_daily_demand",
                "estimated_consumed_before_expiry",
                "potential_wastage_units",
                "potential_wastage_value_usd",
                "can_consume_before_expiry",
                "expiry_status",
            ]
        )

    df = batches_df.copy()
    df["expiry_date_parsed"] = pd.to_datetime(df["expiry_date"]).dt.date
    df["days_to_expiry"] = [
        (exp_d - simulation_date).days for exp_d in df["expiry_date_parsed"].tolist()
    ]
    df["is_expired"] = df["days_to_expiry"] < 0
    df["is_near_expiry"] = (~df["is_expired"]) & (df["days_to_expiry"] <= near_expiry_days)

    demand_lookup: dict[tuple[str, str], float] = {}
    if not forecasts_df.empty and "predicted_daily_demand" in forecasts_df.columns:
        for row in forecasts_df[["hospital_id", "medicine_id", "predicted_daily_demand"]].itertuples(index=False):
            demand_lookup[(row.hospital_id, row.medicine_id)] = max(0.0, float(row.predicted_daily_demand))

    # Sort deterministically for FEFO allocation: earliest expiry first, then received_date, batch_id
    df = df.sort_values(
        ["hospital_id", "medicine_id", "expiry_date_parsed", "received_date", "batch_id"]
    ).reset_index(drop=True)

    results: list[dict[str, object]] = []
    for (hosp_id, med_id), group in df.groupby(["hospital_id", "medicine_id"], sort=False):
        daily_demand = demand_lookup.get((hosp_id, med_id), 0.0)
        consumed_days_cursor = 0.0
        fefo_rank = 1

        for row in group.itertuples(index=False):
            qty = int(row.quantity)
            days_left = int(row.days_to_expiry)
            unit_cost = float(row.unit_cost_usd)

            if bool(row.is_expired):
                usable_qty = 0
                rank_val = None
                est_consumed = 0.0
                wastage = float(qty)
                can_consume = False
            else:
                usable_qty = qty
                rank_val = fefo_rank
                fefo_rank += 1

                if qty == 0:
                    est_consumed = 0.0
                    wastage = 0.0
                    can_consume = True
                elif daily_demand <= 0.0:
                    est_consumed = 0.0
                    wastage = float(qty)
                    can_consume = False
                else:
                    available_window_days = max(0.0, float(days_left) - consumed_days_cursor)
                    max_consumable = available_window_days * daily_demand
                    est_consumed = min(float(qty), max_consumable)
                    wastage = max(0.0, float(qty) - est_consumed)
                    consumed_days_cursor += est_consumed / daily_demand
                    can_consume = wastage <= 1e-6

            est_consumed_rounded = round(est_consumed, 2)
            wastage_rounded = round(wastage, 2)
            wastage_value = round(wastage_rounded * unit_cost, 2)
            status = _classify_expiry_status(
                days_to_expiry=days_left,
                potential_wastage_units=wastage_rounded,
                near_expiry_days=near_expiry_days,
                critical_expiry_days=critical_expiry_days,
            )

            results.append(
                {
                    "batch_id": row.batch_id,
                    "hospital_id": hosp_id,
                    "medicine_id": med_id,
                    "supplier_id": row.supplier_id,
                    "lot_number": row.lot_number,
                    "quantity": qty,
                    "usable_quantity": usable_qty,
                    "received_date": row.received_date,
                    "expiry_date": row.expiry_date,
                    "unit_cost_usd": unit_cost,
                    "days_to_expiry": days_left,
                    "is_expired": bool(row.is_expired),
                    "is_near_expiry": bool(row.is_near_expiry),
                    "fefo_rank": rank_val,
                    "predicted_daily_demand": round(daily_demand, 2),
                    "estimated_consumed_before_expiry": est_consumed_rounded,
                    "potential_wastage_units": wastage_rounded,
                    "potential_wastage_value_usd": wastage_value,
                    "can_consume_before_expiry": bool(can_consume),
                    "expiry_status": status,
                }
            )

    result_df = pd.DataFrame(results)

    if hospitals_df is not None and not hospitals_df.empty:
        result_df = result_df.merge(
            hospitals_df[["hospital_id", "name"]].rename(columns={"name": "hospital_name"}),
            on="hospital_id",
            how="left",
        )
    if medicines_df is not None and not medicines_df.empty:
        result_df = result_df.merge(
            medicines_df[["medicine_id", "name", "unit", "criticality"]].rename(
                columns={"name": "medicine_name"}
            ),
            on="medicine_id",
            how="left",
        )

    result_df["_status_rank"] = result_df["expiry_status"].map(EXPIRY_STATUS_ORDER).fillna(99)
    result_df = result_df.sort_values(
        ["_status_rank", "days_to_expiry", "potential_wastage_units"],
        ascending=[True, True, False],
    ).drop(columns="_status_rank").reset_index(drop=True)

    return result_df


def get_expiry_risks(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    recent_window_days: int = FORECAST_RECENT_WINDOW_DAYS,
    forecast_horizon_days: int = FORECAST_HORIZON_DAYS,
    near_expiry_days: int = NEAR_EXPIRY_DAYS,
    critical_expiry_days: int = CRITICAL_EXPIRY_DAYS,
) -> pd.DataFrame:
    """Load SQLite data and return FEFO batch expiry risk analysis."""
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)
    batches_df = fetch_table_df("inventory_batches", db_path)
    consumption_df = fetch_table_df("daily_consumption", db_path)

    forecasts_df = compute_demand_forecasts(
        consumption_df=consumption_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        recent_window_days=recent_window_days,
        forecast_horizon_days=forecast_horizon_days,
    )

    return compute_expiry_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
    )

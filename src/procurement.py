"""Procurement planning engine for MediSentinel AI.

Calculates remaining medicine shortages after feasible redistribution and
recommends supplier procurement orders without double-counting stock or transfers.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_PROCUREMENT_HORIZON_DAYS,
    DEFAULT_RECEIVER_TARGET_DAYS,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    HIGH_SHORTAGE_DAYS,
    MODERATE_SHORTAGE_DAYS,
)
from src.db import fetch_table_df
from src.forecasting import compute_demand_forecasts
from src.redistribution import RedistributionPlan, plan_redistribution
from src.stockout import compute_stockout_risks


def _select_best_supplier(
    suppliers_df: pd.DataFrame,
    requires_cold_chain: bool,
) -> dict[str, object] | None:
    """Select the fastest reliable supplier satisfying cold-chain requirements."""
    if suppliers_df.empty:
        return None

    candidates = suppliers_df.copy()
    if requires_cold_chain:
        candidates = candidates[candidates["cold_chain_certified"] == 1]
    if candidates.empty:
        return None

    candidates = candidates.sort_values(
        ["avg_lead_time_days", "reliability_score", "min_order_qty", "supplier_id"],
        ascending=[True, False, True, True],
    )
    row = candidates.iloc[0]
    return {
        "supplier_id": str(row["supplier_id"]),
        "supplier_name": str(row["name"]),
        "avg_lead_time_days": int(row["avg_lead_time_days"]),
        "min_order_qty": int(row["min_order_qty"]),
        "reliability_score": float(row["reliability_score"]),
    }


def compute_procurement_plan(
    stockout_df: pd.DataFrame,
    redistribution_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    planning_horizon_days: int = DEFAULT_PROCUREMENT_HORIZON_DAYS,
) -> pd.DataFrame:
    """Calculate remaining shortages and recommended procurement orders.

    Uses current usable stock + incoming proposed transfers - outbound proposed
    transfers so inventory and transfer quantities are never double-counted.
    """
    if planning_horizon_days <= 0:
        raise ValueError("planning_horizon_days must be positive.")

    columns = [
        "procurement_id",
        "hospital_id",
        "hospital_name",
        "medicine_id",
        "medicine_name",
        "unit",
        "criticality",
        "predicted_daily_demand",
        "planning_horizon_days",
        "gross_horizon_demand",
        "usable_stock",
        "incoming_transfer_qty",
        "outbound_transfer_qty",
        "projected_stock_after_transfers",
        "shortage_before_transfers",
        "remaining_shortage_qty",
        "recommended_order_qty",
        "supplier_id",
        "supplier_name",
        "avg_lead_time_days",
        "min_order_qty",
        "expected_delivery_date",
        "unit_cost_usd",
        "estimated_order_cost_usd",
        "explanation",
    ]
    if stockout_df.empty or medicines_df.empty:
        return pd.DataFrame(columns=columns)

    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    inbound_map: dict[tuple[str, str], int] = {}
    outbound_map: dict[tuple[str, str], int] = {}
    if not redistribution_df.empty:
        inbound_series = (
            redistribution_df.groupby(["to_hospital_id", "medicine_id"])["recommended_qty"]
            .sum()
        )
        inbound_map = {
            (str(k[0]), str(k[1])): int(v) for k, v in inbound_series.items()
        }

        outbound_series = (
            redistribution_df.groupby(["from_hospital_id", "medicine_id"])["recommended_qty"]
            .sum()
        )
        outbound_map = {
            (str(k[0]), str(k[1])): int(v) for k, v in outbound_series.items()
        }

    records: list[dict[str, object]] = []
    proc_counter = 1

    for row in stockout_df.itertuples(index=False):
        hosp_id = str(row.hospital_id)
        med_id = str(row.medicine_id)
        raw_demand = getattr(row, "predicted_daily_demand", 0.0)
        raw_usable = getattr(row, "usable_stock", 0)
        demand = 0.0 if pd.isna(raw_demand) else max(0.0, float(raw_demand))
        usable_stock = 0 if pd.isna(raw_usable) else max(0, int(raw_usable))
        incoming_qty = inbound_map.get((hosp_id, med_id), 0)
        outbound_qty = outbound_map.get((hosp_id, med_id), 0)

        projected_stock = max(0, usable_stock + incoming_qty - outbound_qty)
        gross_demand = int(np.ceil(demand * planning_horizon_days))
        shortage_before = max(0, gross_demand - usable_stock)
        remaining_shortage = max(0, gross_demand - projected_stock)

        if remaining_shortage <= 0:
            continue

        med_meta = med_lookup.get(med_id, {})
        requires_cold = int(med_meta.get("requires_cold_chain", 0)) == 1
        unit_cost = float(med_meta.get("unit_cost_usd", 0.0))

        supplier = _select_best_supplier(suppliers_df, requires_cold_chain=requires_cold)
        if supplier is not None:
            min_qty = int(supplier["min_order_qty"])
            order_qty = max(remaining_shortage, min_qty)
            lead_days = int(supplier["avg_lead_time_days"])
            expected_date = (simulation_date + timedelta(days=lead_days)).isoformat()
            supplier_id = str(supplier["supplier_id"])
            supplier_name = str(supplier["supplier_name"])
        else:
            min_qty = 1
            order_qty = remaining_shortage
            lead_days = None
            expected_date = None
            supplier_id = None
            supplier_name = "No eligible supplier"

        moq_note = (
            f" Raised from {remaining_shortage} to supplier MOQ ({min_qty})."
            if supplier is not None and order_qty > remaining_shortage
            else ""
        )
        transfer_note = (
            f" (+{incoming_qty} inbound transfer, -{outbound_qty} outbound transfer)"
            if (incoming_qty > 0 or outbound_qty > 0)
            else ""
        )
        explanation = (
            f"{planning_horizon_days}d horizon requires {gross_demand} {row.unit} "
            f"({demand:.2f}/day). Projected usable stock is {projected_stock} "
            f"[{usable_stock} current{transfer_note}], leaving a {remaining_shortage}-unit deficit."
            f"{moq_note} Order {order_qty} via {supplier_name}"
            + (f" (lead time {lead_days}d, ETA {expected_date})." if lead_days is not None else ".")
        )

        records.append(
            {
                "procurement_id": f"PRC-{proc_counter:04d}",
                "hospital_id": hosp_id,
                "hospital_name": str(row.hospital_name),
                "medicine_id": med_id,
                "medicine_name": str(row.medicine_name),
                "unit": str(row.unit),
                "criticality": str(row.criticality),
                "predicted_daily_demand": round(demand, 2),
                "planning_horizon_days": int(planning_horizon_days),
                "gross_horizon_demand": gross_demand,
                "usable_stock": usable_stock,
                "incoming_transfer_qty": incoming_qty,
                "outbound_transfer_qty": outbound_qty,
                "projected_stock_after_transfers": projected_stock,
                "shortage_before_transfers": shortage_before,
                "remaining_shortage_qty": remaining_shortage,
                "recommended_order_qty": int(order_qty),
                "supplier_id": supplier_id,
                "supplier_name": supplier_name,
                "avg_lead_time_days": lead_days,
                "min_order_qty": min_qty if supplier is not None else None,
                "expected_delivery_date": expected_date,
                "unit_cost_usd": unit_cost,
                "estimated_order_cost_usd": round(order_qty * unit_cost, 2),
                "explanation": explanation,
            }
        )
        proc_counter += 1

    if not records:
        return pd.DataFrame(columns=columns)

    result_df = pd.DataFrame(records)
    return result_df.sort_values(
        ["remaining_shortage_qty", "estimated_order_cost_usd"],
        ascending=[False, False],
    ).reset_index(drop=True)


def get_action_engine_plan(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    safety_buffer_days_override: int | None = None,
    receiver_target_days: float = DEFAULT_RECEIVER_TARGET_DAYS,
    planning_horizon_days: int = DEFAULT_PROCUREMENT_HORIZON_DAYS,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
) -> tuple[RedistributionPlan, pd.DataFrame]:
    """Run both safe redistribution and residual procurement planning from SQLite."""
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)
    batches_df = fetch_table_df("inventory_batches", db_path)
    consumption_df = fetch_table_df("daily_consumption", db_path)
    routes_df = fetch_table_df("transport_routes", db_path)
    suppliers_df = fetch_table_df("suppliers", db_path)

    forecasts_df = compute_demand_forecasts(
        consumption_df=consumption_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        recent_window_days=FORECAST_RECENT_WINDOW_DAYS,
        forecast_horizon_days=FORECAST_HORIZON_DAYS,
    )
    stockout_df = compute_stockout_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
    )
    redistribution_plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=simulation_date,
        safety_buffer_days_override=safety_buffer_days_override,
        receiver_target_days=receiver_target_days,
    )
    procurement_df = compute_procurement_plan(
        stockout_df=stockout_df,
        redistribution_df=redistribution_plan.recommendations,
        medicines_df=medicines_df,
        suppliers_df=suppliers_df,
        simulation_date=simulation_date,
        planning_horizon_days=planning_horizon_days,
    )
    return redistribution_plan, procurement_df

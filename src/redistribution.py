"""Safe inter-hospital medicine redistribution planner for MediSentinel AI.

Matches shortage facilities with surplus donors using deterministic safety-buffer
protection, FEFO batch priority, cold-chain validation, and route delivery-time
checks. Produces proposals only—never executes real stock movements.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_RECEIVER_TARGET_DAYS,
    DEFAULT_SAFETY_BUFFER_DAYS,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    HIGH_SHORTAGE_DAYS,
    MODERATE_SHORTAGE_DAYS,
)
from src.db import fetch_table_df
from src.forecasting import compute_demand_forecasts
from src.stockout import RISK_ORDER, compute_stockout_risks


CRITICALITY_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "STANDARD": 2,
}


@dataclass
class RedistributionPlan:
    """Container for redistribution proposals and verification tables."""

    recommendations: pd.DataFrame
    donor_verification: pd.DataFrame
    receiver_coverage: pd.DataFrame


def _resolve_safety_buffer_days(
    hospital_buffer: float | int | None,
    override_days: int | None,
) -> int:
    """Return effective donor safety buffer days using optional override or hospital default."""
    if override_days is not None:
        return max(0, int(override_days))
    if hospital_buffer is not None and not pd.isna(hospital_buffer):
        return max(0, int(hospital_buffer))
    return DEFAULT_SAFETY_BUFFER_DAYS


def _is_delivery_on_time(
    simulation_date: date,
    transit_hours: float,
    days_of_cover: float,
    estimated_stockout_date: str | None,
) -> tuple[bool, date]:
    """Check whether a transfer arrives on or before the receiving hospital's stockout."""
    arrival_dt = datetime.combine(simulation_date, time.min) + timedelta(hours=float(transit_hours))
    arrival_date = arrival_dt.date()

    if estimated_stockout_date is None or not np.isfinite(days_of_cover):
        return True, arrival_date

    stockout_date = date.fromisoformat(str(estimated_stockout_date))
    transit_days = float(transit_hours) / 24.0

    # Reject if arrival date is after stockout date, or if transit exceeds remaining fractional days
    if arrival_date > stockout_date:
        return False, arrival_date
    if days_of_cover > 0.0 and transit_days > float(days_of_cover):
        return False, arrival_date
    return True, arrival_date


def plan_redistribution(
    stockout_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    safety_buffer_days_override: int | None = None,
    receiver_target_days: float = DEFAULT_RECEIVER_TARGET_DAYS,
    shortage_risk_levels: tuple[str, ...] = ("CRITICAL", "HIGH"),
) -> RedistributionPlan:
    """Compute safe, FEFO-ordered redistribution proposals without executing transfers.

    Guarantees:
    - Expired batches (expiry_date < simulation_date) are never transferred.
    - Donor stock never drops below donor_safety_stock = ceil(demand * safety_buffer_days).
    - No batch or donor surplus unit is allocated more than once.
    - Transfers arriving after estimated_stockout_date or lacking required cold-chain
      capability are never recommended.
    """
    if receiver_target_days <= 0:
        raise ValueError("receiver_target_days must be positive.")
    if safety_buffer_days_override is not None and safety_buffer_days_override < 0:
        raise ValueError("safety_buffer_days_override cannot be negative.")

    empty_recs = pd.DataFrame(
        columns=[
            "recommendation_id",
            "status",
            "medicine_id",
            "medicine_name",
            "unit",
            "criticality",
            "from_hospital_id",
            "from_hospital_name",
            "to_hospital_id",
            "to_hospital_name",
            "batch_id",
            "lot_number",
            "batch_expiry_date",
            "days_to_expiry",
            "route_id",
            "distance_km",
            "transit_hours",
            "estimated_arrival_date",
            "estimated_transfer_cost_usd",
            "recommended_qty",
            "receiver_risk_before",
            "receiver_days_of_cover_before",
            "receiver_stockout_date_before",
            "donor_usable_before",
            "donor_safety_stock",
            "donor_usable_after",
            "reasoning",
        ]
    )

    if stockout_df.empty or hospitals_df.empty or medicines_df.empty:
        return RedistributionPlan(
            recommendations=empty_recs,
            donor_verification=pd.DataFrame(),
            receiver_coverage=pd.DataFrame(),
        )

    hosp_lookup = hospitals_df.set_index("hospital_id").to_dict(orient="index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    # 1. Prepare active transport routes indexed by (origin, destination)
    active_routes: dict[tuple[str, str], dict[str, object]] = {}
    if not routes_df.empty:
        for r in routes_df[routes_df["is_active"] == 1].itertuples(index=False):
            active_routes[(r.origin_hospital_id, r.destination_hospital_id)] = {
                "route_id": r.route_id,
                "distance_km": float(r.distance_km),
                "transit_hours": float(r.transit_hours),
                "cold_chain_supported": int(r.cold_chain_supported),
                "transfer_cost_per_unit": float(r.transfer_cost_per_unit),
            }

    # 2. Prepare eligible non-expired batches sorted in FEFO order (earliest expiry first)
    eligible_batches_by_pair: dict[tuple[str, str], list[dict[str, object]]] = {}
    remaining_batch_qty: dict[str, int] = {}
    if not batches_df.empty:
        b_df = batches_df.copy()
        b_df["expiry_date_parsed"] = pd.to_datetime(b_df["expiry_date"]).dt.date
        b_df = b_df[(b_df["expiry_date_parsed"] >= simulation_date) & (b_df["quantity"] > 0)].copy()
        b_df = b_df.sort_values(["expiry_date_parsed", "received_date", "batch_id"])

        for row in b_df.itertuples(index=False):
            batch_id = str(row.batch_id)
            qty = int(row.quantity)
            remaining_batch_qty[batch_id] = qty
            key = (str(row.hospital_id), str(row.medicine_id))
            eligible_batches_by_pair.setdefault(key, []).append(
                {
                    "batch_id": batch_id,
                    "lot_number": str(row.lot_number),
                    "expiry_date": str(row.expiry_date),
                    "expiry_date_parsed": row.expiry_date_parsed,
                    "days_to_expiry": int((row.expiry_date_parsed - simulation_date).days),
                    "initial_qty": qty,
                }
            )

    # 3. Compute donor safety stock and transferable surplus for every hospital-medicine pair
    donor_state: dict[tuple[str, str], dict[str, object]] = {}
    for row in stockout_df.itertuples(index=False):
        hosp_id = str(row.hospital_id)
        med_id = str(row.medicine_id)
        hosp_meta = hosp_lookup.get(hosp_id, {})
        buffer_days = _resolve_safety_buffer_days(
            getattr(row, "safety_buffer_days", hosp_meta.get("safety_buffer_days")),
            safety_buffer_days_override,
        )
        demand = max(0.0, float(row.predicted_daily_demand))
        usable_stock = max(0, int(row.usable_stock))
        safety_stock = int(np.ceil(demand * buffer_days))
        available_surplus = max(0, usable_stock - safety_stock)

        donor_state[(hosp_id, med_id)] = {
            "hospital_id": hosp_id,
            "hospital_name": str(row.hospital_name),
            "medicine_id": med_id,
            "medicine_name": str(row.medicine_name),
            "usable_stock": usable_stock,
            "predicted_daily_demand": round(demand, 2),
            "safety_buffer_days": buffer_days,
            "donor_safety_stock": safety_stock,
            "max_transferable_qty": available_surplus,
            "remaining_surplus": available_surplus,
            "proposed_outbound_qty": 0,
        }

    # 4. Identify and prioritize receiving hospitals in shortage
    receivers_df = stockout_df[stockout_df["risk_level"].isin(shortage_risk_levels)].copy()
    if not receivers_df.empty:
        receivers_df["_risk_rank"] = receivers_df["risk_level"].map(RISK_ORDER).fillna(99)
        receivers_df["_crit_rank"] = receivers_df["criticality"].map(CRITICALITY_ORDER).fillna(99)
        receivers_df = receivers_df.sort_values(
            ["_risk_rank", "days_of_cover", "_crit_rank", "hospital_id", "medicine_id"]
        )

    recommendations: list[dict[str, object]] = []
    receiver_tracking: list[dict[str, object]] = []
    rec_counter = 1

    for recv in receivers_df.itertuples(index=False):
        recv_hosp_id = str(recv.hospital_id)
        med_id = str(recv.medicine_id)
        recv_demand = max(0.0, float(recv.predicted_daily_demand))
        recv_usable = max(0, int(recv.usable_stock))
        recv_buffer = _resolve_safety_buffer_days(
            getattr(recv, "safety_buffer_days", None),
            safety_buffer_days_override,
        )
        effective_target_days = max(float(receiver_target_days), float(recv_buffer))
        target_units = int(np.ceil(recv_demand * effective_target_days))
        initial_deficit = max(0, target_units - recv_usable)

        if initial_deficit == 0:
            continue

        med_meta = med_lookup.get(med_id, {})
        requires_cold = int(med_meta.get("requires_cold_chain", 0)) == 1
        recv_meta = hosp_lookup.get(recv_hosp_id, {})
        recv_cold_ok = int(recv_meta.get("cold_chain_capable", 0)) == 1

        remaining_need = initial_deficit
        inbound_total = 0

        if not (requires_cold and not recv_cold_ok):
            # Rank candidate donors with positive surplus and valid timely routes
            candidate_donors: list[tuple[float, float, int, str, dict[str, object], date]] = []
            for (donor_hosp_id, donor_med_id), d_info in donor_state.items():
                if donor_med_id != med_id or donor_hosp_id == recv_hosp_id:
                    continue
                if int(d_info["remaining_surplus"]) <= 0:
                    continue

                route = active_routes.get((donor_hosp_id, recv_hosp_id))
                if route is None:
                    continue
                if requires_cold and int(route["cold_chain_supported"]) != 1:
                    continue

                on_time, arrival_date = _is_delivery_on_time(
                    simulation_date=simulation_date,
                    transit_hours=float(route["transit_hours"]),
                    days_of_cover=float(recv.days_of_cover),
                    estimated_stockout_date=recv.estimated_stockout_date,
                )
                if not on_time:
                    continue

                candidate_donors.append(
                    (
                        float(route["transit_hours"]),
                        float(route["transfer_cost_per_unit"]),
                        -int(d_info["remaining_surplus"]),
                        donor_hosp_id,
                        route,
                        arrival_date,
                    )
                )

            candidate_donors.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

            for _, _, _, donor_hosp_id, route, arrival_date in candidate_donors:
                if remaining_need <= 0:
                    break

                d_info = donor_state[(donor_hosp_id, med_id)]
                donor_batches = eligible_batches_by_pair.get((donor_hosp_id, med_id), [])

                for batch in donor_batches:
                    if remaining_need <= 0 or int(d_info["remaining_surplus"]) <= 0:
                        break
                    # Never transfer a batch that would expire before delivery arrives
                    if batch["expiry_date_parsed"] < arrival_date:
                        continue

                    batch_id = str(batch["batch_id"])
                    batch_avail = remaining_batch_qty.get(batch_id, 0)
                    if batch_avail <= 0:
                        continue

                    alloc_qty = min(remaining_need, int(d_info["remaining_surplus"]), batch_avail)
                    if alloc_qty <= 0:
                        continue

                    # Atomically deduct from batch, donor surplus, and receiver need
                    remaining_batch_qty[batch_id] = batch_avail - alloc_qty
                    donor_before_projected = int(d_info["usable_stock"]) - int(d_info["proposed_outbound_qty"])
                    d_info["remaining_surplus"] = int(d_info["remaining_surplus"]) - alloc_qty
                    d_info["proposed_outbound_qty"] = int(d_info["proposed_outbound_qty"]) + alloc_qty
                    donor_after_projected = int(d_info["usable_stock"]) - int(d_info["proposed_outbound_qty"])

                    remaining_need -= alloc_qty
                    inbound_total += alloc_qty

                    transfer_cost = round(alloc_qty * float(route["transfer_cost_per_unit"]), 2)
                    reasoning = (
                        f"{recv.hospital_name} is {recv.risk_level} ({recv.days_of_cover:.2f}d cover, "
                        f"stockout {recv.estimated_stockout_date}); {d_info['hospital_name']} holds "
                        f"surplus above {d_info['safety_buffer_days']}d safety buffer "
                        f"({donor_after_projected}/{d_info['donor_safety_stock']} remaining); "
                        f"FEFO batch {batch_id} expires {batch['expiry_date']}; "
                        f"route {route['route_id']} delivers in {route['transit_hours']}h "
                        f"(by {arrival_date.isoformat()})."
                    )

                    recommendations.append(
                        {
                            "recommendation_id": f"RED-{rec_counter:04d}",
                            "status": "PROPOSED",
                            "medicine_id": med_id,
                            "medicine_name": str(recv.medicine_name),
                            "unit": str(recv.unit),
                            "criticality": str(recv.criticality),
                            "from_hospital_id": donor_hosp_id,
                            "from_hospital_name": str(d_info["hospital_name"]),
                            "to_hospital_id": recv_hosp_id,
                            "to_hospital_name": str(recv.hospital_name),
                            "batch_id": batch_id,
                            "lot_number": str(batch["lot_number"]),
                            "batch_expiry_date": str(batch["expiry_date"]),
                            "days_to_expiry": int(batch["days_to_expiry"]),
                            "route_id": str(route["route_id"]),
                            "distance_km": float(route["distance_km"]),
                            "transit_hours": float(route["transit_hours"]),
                            "estimated_arrival_date": arrival_date.isoformat(),
                            "estimated_transfer_cost_usd": transfer_cost,
                            "recommended_qty": int(alloc_qty),
                            "receiver_risk_before": str(recv.risk_level),
                            "receiver_days_of_cover_before": float(recv.days_of_cover),
                            "receiver_stockout_date_before": recv.estimated_stockout_date,
                            "donor_usable_before": donor_before_projected,
                            "donor_safety_stock": int(d_info["donor_safety_stock"]),
                            "donor_usable_after": donor_after_projected,
                            "reasoning": reasoning,
                        }
                    )
                    rec_counter += 1

        projected_stock = recv_usable + inbound_total
        projected_cover = round(projected_stock / recv_demand, 2) if recv_demand > 0 else np.inf
        if remaining_need == 0:
            cov_status = "FULLY_COVERED"
        elif inbound_total > 0:
            cov_status = "PARTIALLY_COVERED"
        else:
            cov_status = "UNCOVERED"

        receiver_tracking.append(
            {
                "hospital_id": recv_hosp_id,
                "hospital_name": str(recv.hospital_name),
                "medicine_id": med_id,
                "medicine_name": str(recv.medicine_name),
                "risk_level_before": str(recv.risk_level),
                "usable_stock_before": recv_usable,
                "predicted_daily_demand": round(recv_demand, 2),
                "target_stock_units": target_units,
                "initial_deficit_qty": initial_deficit,
                "proposed_inbound_qty": inbound_total,
                "remaining_shortage_qty": remaining_need,
                "projected_usable_stock": projected_stock,
                "projected_days_of_cover": projected_cover,
                "coverage_status": cov_status,
            }
        )

    recs_df = pd.DataFrame(recommendations) if recommendations else empty_recs

    donor_rows = []
    for d_info in donor_state.values():
        projected_remaining = int(d_info["usable_stock"]) - int(d_info["proposed_outbound_qty"])
        safety_stock = int(d_info["donor_safety_stock"])
        outbound_qty = int(d_info["proposed_outbound_qty"])
        max_transferable = int(d_info["max_transferable_qty"])
        donor_rows.append(
            {
                "hospital_id": d_info["hospital_id"],
                "hospital_name": d_info["hospital_name"],
                "medicine_id": d_info["medicine_id"],
                "medicine_name": d_info["medicine_name"],
                "usable_stock": d_info["usable_stock"],
                "predicted_daily_demand": d_info["predicted_daily_demand"],
                "safety_buffer_days": d_info["safety_buffer_days"],
                "donor_safety_stock": safety_stock,
                "max_transferable_qty": max_transferable,
                "proposed_outbound_qty": outbound_qty,
                "projected_remaining_stock": projected_remaining,
                "is_eligible_donor": max_transferable > 0,
                "meets_safety_buffer": projected_remaining >= safety_stock,
                "buffer_preserved": (outbound_qty == 0) or (projected_remaining >= safety_stock),
            }
        )

    donor_verification_df = (
        pd.DataFrame(donor_rows)
        .sort_values(["proposed_outbound_qty", "max_transferable_qty"], ascending=[False, False])
        .reset_index(drop=True)
    )
    receiver_coverage_df = (
        pd.DataFrame(receiver_tracking)
        if receiver_tracking
        else pd.DataFrame(
            columns=[
                "hospital_id",
                "hospital_name",
                "medicine_id",
                "medicine_name",
                "risk_level_before",
                "usable_stock_before",
                "predicted_daily_demand",
                "target_stock_units",
                "initial_deficit_qty",
                "proposed_inbound_qty",
                "remaining_shortage_qty",
                "projected_usable_stock",
                "projected_days_of_cover",
                "coverage_status",
            ]
        )
    )

    return RedistributionPlan(
        recommendations=recs_df,
        donor_verification=donor_verification_df,
        receiver_coverage=receiver_coverage_df,
    )


def get_redistribution_plan(
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    safety_buffer_days_override: int | None = None,
    receiver_target_days: float = DEFAULT_RECEIVER_TARGET_DAYS,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
) -> RedistributionPlan:
    """Load SQLite tables and compute a safe redistribution plan."""
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)
    batches_df = fetch_table_df("inventory_batches", db_path)
    consumption_df = fetch_table_df("daily_consumption", db_path)
    routes_df = fetch_table_df("transport_routes", db_path)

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

    return plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=simulation_date,
        safety_buffer_days_override=safety_buffer_days_override,
        receiver_target_days=receiver_target_days,
    )

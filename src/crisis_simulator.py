"""What-if crisis simulation engine for MediSentinel AI.

Supports configurable Demand Surge, Delivery Delay, Medicine/Batch Recall,
and Combined Crisis scenarios. Operates exclusively on in-memory copies of
DataFrames and reuses Phase 2 and Phase 3 calculation modules without modifying
the SQLite database or executing real transfers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_EXPIRY_DAYS,
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_PROCUREMENT_HORIZON_DAYS,
    DEFAULT_RECEIVER_TARGET_DAYS,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    HIGH_SHORTAGE_DAYS,
    MODERATE_SHORTAGE_DAYS,
    NEAR_EXPIRY_DAYS,
)
from src.db import fetch_table_df
from src.expiry import compute_expiry_risks
from src.forecasting import compute_demand_forecasts
from src.procurement import compute_procurement_plan
from src.redistribution import RedistributionPlan, plan_redistribution
from src.stockout import compute_stockout_risks, summarize_hospital_shortages


@dataclass
class CrisisScenario:
    """Configurable parameters for a hypothetical supply-chain crisis."""

    demand_surge_pct: float = 0.0
    delivery_delay_days: float = 0.0
    transport_delay_hours: float | None = None
    supplier_delay_days: int | None = None
    recalled_medicine_id: str | None = None
    recalled_batch_id: str | None = None
    surge_medicine_id: str | None = None

    def effective_transport_delay_hours(self) -> float:
        """Return additional transit hours applied to inter-hospital routes."""
        if self.transport_delay_hours is not None:
            return max(0.0, float(self.transport_delay_hours))
        return max(0.0, float(self.delivery_delay_days) * 24.0)

    def effective_supplier_delay_days(self) -> int:
        """Return additional lead-time days applied to external suppliers."""
        if self.supplier_delay_days is not None:
            return max(0, int(self.supplier_delay_days))
        return max(0, int(np.ceil(float(self.delivery_delay_days))))

    def is_active(self) -> bool:
        """Return True when any crisis stress parameter is enabled."""
        return (
            self.demand_surge_pct > 0.0
            or self.effective_transport_delay_hours() > 0.0
            or self.effective_supplier_delay_days() > 0
            or bool(self.recalled_medicine_id)
            or bool(self.recalled_batch_id)
        )


@dataclass
class PipelineSnapshot:
    """Complete deterministic snapshot of Phases 2 and 3 outputs."""

    forecasts: pd.DataFrame
    stockout: pd.DataFrame
    hospital_summary: pd.DataFrame
    expiry: pd.DataFrame
    redistribution: RedistributionPlan
    procurement: pd.DataFrame
    metrics: dict[str, float | int]


@dataclass
class CrisisSimulationResult:
    """Side-by-side baseline vs. simulated crisis outputs and impact tables."""

    scenario: CrisisScenario
    baseline: PipelineSnapshot
    crisis: PipelineSnapshot
    comparison_metrics: dict[str, dict[str, float | int]]
    hospital_comparison: pd.DataFrame
    delayed_delivery_impacts: pd.DataFrame
    recalled_batches: pd.DataFrame


def _summarize_snapshot_metrics(
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_plan: RedistributionPlan,
    procurement_df: pd.DataFrame,
    recalled_units: int = 0,
) -> dict[str, float | int]:
    """Compute scalar KPI metrics from a pipeline snapshot."""
    recs = redistribution_plan.recommendations
    return {
        "critical_shortages": int((stockout_df["risk_level"] == "CRITICAL").sum()) if not stockout_df.empty else 0,
        "high_shortages": int((stockout_df["risk_level"] == "HIGH").sum()) if not stockout_df.empty else 0,
        "moderate_shortages": int((stockout_df["risk_level"] == "MODERATE").sum()) if not stockout_df.empty else 0,
        "total_usable_stock": int(stockout_df["usable_stock"].sum()) if not stockout_df.empty else 0,
        "recalled_units": int(recalled_units),
        "near_expiry_batches": int(
            expiry_df["expiry_status"].isin(["EXPIRED", "CRITICAL_EXPIRY", "NEAR_EXPIRY"]).sum()
        )
        if not expiry_df.empty
        else 0,
        "projected_wastage_units": round(float(expiry_df["potential_wastage_units"].sum()), 2)
        if not expiry_df.empty
        else 0.0,
        "projected_wastage_value_usd": round(float(expiry_df["potential_wastage_value_usd"].sum()), 2)
        if not expiry_df.empty
        else 0.0,
        "proposed_transfers": int(len(recs)),
        "units_redistributed": int(recs["recommended_qty"].sum()) if not recs.empty else 0,
        "remaining_shortage_units": int(procurement_df["remaining_shortage_qty"].sum())
        if not procurement_df.empty
        else 0,
        "recommended_order_units": int(procurement_df["recommended_order_qty"].sum())
        if not procurement_df.empty
        else 0,
        "estimated_procurement_cost_usd": round(float(procurement_df["estimated_order_cost_usd"].sum()), 2)
        if not procurement_df.empty
        else 0.0,
    }


def _evaluate_pipeline(
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    simulation_date: date,
    critical_days: float,
    high_days: float,
    moderate_days: float,
    near_expiry_days: int,
    critical_expiry_days: int,
    safety_buffer_override: int | None,
    receiver_target_days: float,
    planning_horizon_days: int,
    recalled_units: int = 0,
) -> PipelineSnapshot:
    """Execute Phases 2 and 3 analytics cleanly on the supplied DataFrames."""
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
    hospital_summary_df = summarize_hospital_shortages(stockout_df)
    expiry_df = compute_expiry_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=simulation_date,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
    )
    redistribution_plan = plan_redistribution(
        stockout_df=stockout_df,
        batches_df=batches_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        routes_df=routes_df,
        simulation_date=simulation_date,
        safety_buffer_days_override=safety_buffer_override,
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
    metrics = _summarize_snapshot_metrics(
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        redistribution_plan=redistribution_plan,
        procurement_df=procurement_df,
        recalled_units=recalled_units,
    )
    return PipelineSnapshot(
        forecasts=forecasts_df,
        stockout=stockout_df,
        hospital_summary=hospital_summary_df,
        expiry=expiry_df,
        redistribution=redistribution_plan,
        procurement=procurement_df,
        metrics=metrics,
    )


def _apply_crisis_mutations(
    consumption_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    scenario: CrisisScenario,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create isolated copies of supply-chain tables with crisis parameters applied."""
    sim_consumption = consumption_df.copy()
    sim_batches = batches_df.copy()
    sim_routes = routes_df.copy()
    sim_suppliers = suppliers_df.copy()

    # A. Demand Surge
    if scenario.demand_surge_pct > 0.0 and not sim_consumption.empty:
        multiplier = 1.0 + (float(scenario.demand_surge_pct) / 100.0)
        sim_consumption["units_used"] = sim_consumption["units_used"].astype(float)
        if scenario.surge_medicine_id:
            mask = sim_consumption["medicine_id"] == scenario.surge_medicine_id
            sim_consumption.loc[mask, "units_used"] = sim_consumption.loc[mask, "units_used"] * multiplier
        else:
            sim_consumption["units_used"] = sim_consumption["units_used"] * multiplier

    # B. Delivery Delay (transport routes & supplier lead times)
    extra_hours = scenario.effective_transport_delay_hours()
    if extra_hours > 0.0 and not sim_routes.empty:
        sim_routes["transit_hours"] = sim_routes["transit_hours"].astype(float) + extra_hours

    extra_supplier_days = scenario.effective_supplier_delay_days()
    if extra_supplier_days > 0 and not sim_suppliers.empty:
        sim_suppliers["avg_lead_time_days"] = sim_suppliers["avg_lead_time_days"].astype(int) + extra_supplier_days

    # C. Medicine / Batch Recall
    recalled_batches = pd.DataFrame(columns=sim_batches.columns)
    if not sim_batches.empty and (scenario.recalled_batch_id or scenario.recalled_medicine_id):
        if scenario.recalled_batch_id:
            recall_mask = sim_batches["batch_id"] == scenario.recalled_batch_id
        else:
            recall_mask = sim_batches["medicine_id"] == scenario.recalled_medicine_id
        recalled_batches = sim_batches[recall_mask].copy()
        sim_batches = sim_batches[~recall_mask].copy().reset_index(drop=True)

    return sim_consumption, sim_batches, sim_routes, sim_suppliers, recalled_batches


def _analyze_delayed_deliveries(
    baseline: PipelineSnapshot,
    crisis: PipelineSnapshot,
    scenario: CrisisScenario,
) -> pd.DataFrame:
    """Identify hospitals at risk of stocking out before delayed deliveries arrive."""
    columns = [
        "impact_type",
        "hospital_id",
        "hospital_name",
        "medicine_id",
        "medicine_name",
        "days_of_cover",
        "delivery_time_days",
        "detail",
    ]
    rows: list[dict[str, object]] = []
    extra_hours = scenario.effective_transport_delay_hours()
    extra_supplier_days = scenario.effective_supplier_delay_days()

    if extra_hours > 0.0 and not baseline.redistribution.recommendations.empty:
        crisis_pairs = set(
            zip(
                crisis.redistribution.recommendations["to_hospital_id"],
                crisis.redistribution.recommendations["medicine_id"],
            )
        )
        stockout_lookup = crisis.stockout.set_index(["hospital_id", "medicine_id"]).to_dict(orient="index")
        for rec in baseline.redistribution.recommendations.itertuples(index=False):
            key = (str(rec.to_hospital_id), str(rec.medicine_id))
            delayed_hours = float(rec.transit_hours) + extra_hours
            delayed_days = round(delayed_hours / 24.0, 2)
            crisis_info = stockout_lookup.get(key, {})
            cover = float(crisis_info.get("days_of_cover", rec.receiver_days_of_cover_before))
            if key not in crisis_pairs or (np.isfinite(cover) and delayed_days > cover):
                rows.append(
                    {
                        "impact_type": "REDISTRIBUTION_DELAYED_PAST_STOCKOUT",
                        "hospital_id": str(rec.to_hospital_id),
                        "hospital_name": str(rec.to_hospital_name),
                        "medicine_id": str(rec.medicine_id),
                        "medicine_name": str(rec.medicine_name),
                        "days_of_cover": round(cover, 2) if np.isfinite(cover) else np.inf,
                        "delivery_time_days": delayed_days,
                        "detail": (
                            f"Route {rec.route_id} delayed to {delayed_hours:.1f}h ({delayed_days:.2f}d), "
                            f"exceeding {cover:.2f}d cover before stockout."
                        ),
                    }
                )

    if extra_supplier_days > 0 and not crisis.procurement.empty:
        cover_lookup = crisis.stockout.set_index(["hospital_id", "medicine_id"])["days_of_cover"].to_dict()
        for proc in crisis.procurement.itertuples(index=False):
            if proc.avg_lead_time_days is None or pd.isna(proc.avg_lead_time_days):
                continue
            lead_days = float(proc.avg_lead_time_days)
            cover = float(cover_lookup.get((proc.hospital_id, proc.medicine_id), np.inf))
            if np.isfinite(cover) and cover < lead_days:
                rows.append(
                    {
                        "impact_type": "STOCKOUT_BEFORE_SUPPLIER_DELIVERY",
                        "hospital_id": str(proc.hospital_id),
                        "hospital_name": str(proc.hospital_name),
                        "medicine_id": str(proc.medicine_id),
                        "medicine_name": str(proc.medicine_name),
                        "days_of_cover": round(cover, 2),
                        "delivery_time_days": lead_days,
                        "detail": (
                            f"Supplier {proc.supplier_name} ETA is {int(lead_days)}d (delayed +{extra_supplier_days}d), "
                            f"but current cover is only {cover:.2f}d."
                        ),
                    }
                )

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).drop_duplicates(
        subset=["impact_type", "hospital_id", "medicine_id"]
    ).reset_index(drop=True)


def run_crisis_simulation_from_frames(
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    scenario: CrisisScenario,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
    near_expiry_days: int = NEAR_EXPIRY_DAYS,
    critical_expiry_days: int = CRITICAL_EXPIRY_DAYS,
    safety_buffer_override: int | None = None,
    receiver_target_days: float = DEFAULT_RECEIVER_TARGET_DAYS,
    planning_horizon_days: int = DEFAULT_PROCUREMENT_HORIZON_DAYS,
) -> CrisisSimulationResult:
    """Run baseline and simulated crisis pipelines strictly in-memory on DataFrame copies."""
    if scenario.demand_surge_pct < 0.0:
        raise ValueError("demand_surge_pct cannot be negative.")
    if scenario.delivery_delay_days < 0.0:
        raise ValueError("delivery_delay_days cannot be negative.")

    baseline = _evaluate_pipeline(
        hospitals_df=hospitals_df.copy(),
        medicines_df=medicines_df.copy(),
        batches_df=batches_df.copy(),
        consumption_df=consumption_df.copy(),
        routes_df=routes_df.copy(),
        suppliers_df=suppliers_df.copy(),
        simulation_date=simulation_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
        safety_buffer_override=safety_buffer_override,
        receiver_target_days=receiver_target_days,
        planning_horizon_days=planning_horizon_days,
        recalled_units=0,
    )

    sim_consumption, sim_batches, sim_routes, sim_suppliers, recalled_batches = _apply_crisis_mutations(
        consumption_df=consumption_df,
        batches_df=batches_df,
        routes_df=routes_df,
        suppliers_df=suppliers_df,
        scenario=scenario,
    )
    recalled_units = int(recalled_batches["quantity"].sum()) if not recalled_batches.empty else 0

    crisis = _evaluate_pipeline(
        hospitals_df=hospitals_df.copy(),
        medicines_df=medicines_df.copy(),
        batches_df=sim_batches,
        consumption_df=sim_consumption,
        routes_df=sim_routes,
        suppliers_df=sim_suppliers,
        simulation_date=simulation_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
        safety_buffer_override=safety_buffer_override,
        receiver_target_days=receiver_target_days,
        planning_horizon_days=planning_horizon_days,
        recalled_units=recalled_units,
    )

    comparison_metrics: dict[str, dict[str, float | int]] = {}
    for key, base_val in baseline.metrics.items():
        crisis_val = crisis.metrics[key]
        delta = round(float(crisis_val) - float(base_val), 2) if isinstance(base_val, float) else int(crisis_val) - int(base_val)
        comparison_metrics[key] = {
            "baseline": base_val,
            "crisis": crisis_val,
            "delta": delta,
        }

    hospital_comp = baseline.hospital_summary[
        ["hospital_id", "hospital_name", "critical_count", "high_count", "min_days_of_cover", "total_usable_units"]
    ].merge(
        crisis.hospital_summary[
            ["hospital_id", "critical_count", "high_count", "min_days_of_cover", "total_usable_units"]
        ],
        on="hospital_id",
        suffixes=("_baseline", "_crisis"),
    )
    hospital_comp["critical_delta"] = hospital_comp["critical_count_crisis"] - hospital_comp["critical_count_baseline"]

    delayed_impacts = _analyze_delayed_deliveries(baseline=baseline, crisis=crisis, scenario=scenario)

    return CrisisSimulationResult(
        scenario=scenario,
        baseline=baseline,
        crisis=crisis,
        comparison_metrics=comparison_metrics,
        hospital_comparison=hospital_comp,
        delayed_delivery_impacts=delayed_impacts,
        recalled_batches=recalled_batches,
    )


def run_crisis_simulation(
    scenario: CrisisScenario,
    db_path: Path | str = DEFAULT_DB_PATH,
    simulation_date: date = DEFAULT_SIMULATION_DATE,
    critical_days: float = CRITICAL_SHORTAGE_DAYS,
    high_days: float = HIGH_SHORTAGE_DAYS,
    moderate_days: float = MODERATE_SHORTAGE_DAYS,
    near_expiry_days: int = NEAR_EXPIRY_DAYS,
    critical_expiry_days: int = CRITICAL_EXPIRY_DAYS,
    safety_buffer_override: int | None = None,
    receiver_target_days: float = DEFAULT_RECEIVER_TARGET_DAYS,
    planning_horizon_days: int = DEFAULT_PROCUREMENT_HORIZON_DAYS,
) -> CrisisSimulationResult:
    """Load read-only SQLite tables and run a baseline vs. crisis simulation."""
    hospitals_df = fetch_table_df("hospitals", db_path)
    medicines_df = fetch_table_df("medicines", db_path)
    batches_df = fetch_table_df("inventory_batches", db_path)
    consumption_df = fetch_table_df("daily_consumption", db_path)
    routes_df = fetch_table_df("transport_routes", db_path)
    suppliers_df = fetch_table_df("suppliers", db_path)

    return run_crisis_simulation_from_frames(
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        batches_df=batches_df,
        consumption_df=consumption_df,
        routes_df=routes_df,
        suppliers_df=suppliers_df,
        scenario=scenario,
        simulation_date=simulation_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
        safety_buffer_override=safety_buffer_override,
        receiver_target_days=receiver_target_days,
        planning_horizon_days=planning_horizon_days,
    )

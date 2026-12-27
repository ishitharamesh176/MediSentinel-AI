"""MediSentinel AI — Streamlit Application (Phases 1–5).

Provides simulated healthcare supply-chain intelligence:
- Phase 1: Reproducible SQLite synthetic network & data explorer
- Phase 2: Demand forecasting, stockout risk prediction & FEFO expiry analysis
- Phase 3: Safety-buffer redistribution proposals & residual procurement planner
- Phase 4: What-if crisis simulator & grounded offline/LLM decision explainer
- Phase 5: Demo presets, judge-friendly documentation & visual polish
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ai_explainer import generate_decision_explanation
from src.config import (
    CRITICAL_EXPIRY_DAYS,
    CRITICAL_SHORTAGE_DAYS,
    DEFAULT_DB_PATH,
    DEFAULT_PROCUREMENT_HORIZON_DAYS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RECEIVER_TARGET_DAYS,
    DEFAULT_SAFETY_BUFFER_DAYS,
    DEFAULT_SIMULATION_DATE,
    FORECAST_HORIZON_DAYS,
    FORECAST_RECENT_WINDOW_DAYS,
    HIGH_SHORTAGE_DAYS,
    MAX_DELIVERY_DELAY_DAYS,
    MAX_DEMAND_SURGE_PCT,
    MODERATE_SHORTAGE_DAYS,
    NEAR_EXPIRY_DAYS,
)
from src.crisis_simulator import CrisisScenario, run_crisis_simulation
from src.db import ALL_TABLES, fetch_table_counts, fetch_table_df
from src.expiry import compute_expiry_risks
from src.forecasting import (
    build_consumption_and_forecast_series,
    compute_demand_forecasts,
)
from src.procurement import get_action_engine_plan
from src.simulator import (
    compute_phase1_health_summary,
    ensure_database_seeded,
    generate_and_seed_database,
)
from src.stockout import compute_stockout_risks, summarize_hospital_shortages
from ui.charts import build_consumption_trend_chart, build_days_of_cover_chart
from ui.demo_presets import (
    DEMO_PRESETS,
    apply_expired_batch_demo_preview,
    build_demo_presets,
    style_status_columns,
)

st.set_page_config(
    page_title="MediSentinel AI — Supply Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle laptop-friendly spacing and KPI card styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _reset_crisis_state_to_baseline() -> None:
    """Reset all Phase 4 crisis widget and scenario state to Normal Operations."""
    st.session_state["crisis_surge_pct"] = 0
    st.session_state["crisis_surge_med"] = "ALL"
    st.session_state["crisis_delay_days"] = 0.0
    st.session_state["crisis_recall_med"] = "NONE"
    st.session_state["crisis_recall_batch"] = "ALL_BATCHES"
    st.session_state["widget_crisis_surge_pct"] = 0
    st.session_state["widget_crisis_surge_med"] = "ALL"
    st.session_state["widget_crisis_delay_days"] = 0.0
    st.session_state["widget_crisis_recall_med"] = "NONE"
    st.session_state["widget_crisis_recall_batch"] = "ALL_BATCHES"
    st.session_state["crisis_active_scenario"] = CrisisScenario()
    st.session_state["active_demo_preset"] = DEMO_PRESETS[0].name


def _apply_crisis_scenario_to_state(scenario: CrisisScenario, preset_label: str) -> None:
    """Apply a CrisisScenario to session state so widgets and outputs stay synchronized."""
    surge_med = scenario.surge_medicine_id or "ALL"
    recall_med = scenario.recalled_medicine_id or "NONE"
    recall_batch = scenario.recalled_batch_id or "ALL_BATCHES"

    st.session_state["crisis_surge_pct"] = int(scenario.demand_surge_pct)
    st.session_state["crisis_surge_med"] = surge_med
    st.session_state["crisis_delay_days"] = float(scenario.delivery_delay_days)
    st.session_state["crisis_recall_med"] = recall_med
    st.session_state["crisis_recall_batch"] = recall_batch
    st.session_state["widget_crisis_surge_pct"] = int(scenario.demand_surge_pct)
    st.session_state["widget_crisis_surge_med"] = surge_med
    st.session_state["widget_crisis_delay_days"] = float(scenario.delivery_delay_days)
    st.session_state["widget_crisis_recall_med"] = recall_med
    st.session_state["widget_crisis_recall_batch"] = recall_batch
    st.session_state["crisis_active_scenario"] = scenario
    st.session_state["active_demo_preset"] = preset_label


def _render_predictive_intelligence(
    sim_date,
    critical_days: float,
    high_days: float,
    moderate_days: float,
    near_expiry_days: int,
    critical_expiry_days: int,
) -> None:
    """Render Phase 2 Predictive Intelligence dashboard from SQLite data."""
    hospitals_df = fetch_table_df("hospitals", DEFAULT_DB_PATH)
    medicines_df = fetch_table_df("medicines", DEFAULT_DB_PATH)
    batches_df = fetch_table_df("inventory_batches", DEFAULT_DB_PATH)
    consumption_df = fetch_table_df("daily_consumption", DEFAULT_DB_PATH)

    demo_expired_preview = st.checkbox(
        "Simulate Expired-Batch Demo Preview (in-memory only; does not modify SQLite)",
        value=False,
        key="demo_expired_batch_preview",
        help=(
            "If the loaded dataset has no already-expired batch on the selected simulation date, "
            "adds a temporary in-memory expired batch (BAT-DEMO-EXP) so FEFO exclusion and "
            "EXPIRED status badges can be demonstrated without altering medisentinel.db."
        ),
    )
    if demo_expired_preview:
        batches_df, injected_batch_id = apply_expired_batch_demo_preview(
            batches_df=batches_df,
            simulation_date=sim_date,
        )
        if injected_batch_id is not None:
            st.info(
                f"**In-Memory Demo Preview Active:** Added temporary expired batch `{injected_batch_id}` "
                "(50 units, expired 2 days before simulation date). It is excluded from usable stock and "
                "flagged `EXPIRED` below. Original SQLite data is unchanged."
            )
        else:
            st.info(
                "**In-Memory Demo Preview Active:** The current dataset already contains at least one "
                "expired batch on the selected simulation date. No synthetic preview batch was added."
            )

    forecasts_df = compute_demand_forecasts(
        consumption_df=consumption_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=sim_date,
        recent_window_days=FORECAST_RECENT_WINDOW_DAYS,
        forecast_horizon_days=FORECAST_HORIZON_DAYS,
    )
    stockout_df = compute_stockout_risks(
        batches_df=batches_df,
        forecasts_df=forecasts_df,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        simulation_date=sim_date,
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
        simulation_date=sim_date,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
    )

    critical_count = int((stockout_df["risk_level"] == "CRITICAL").sum())
    high_count = int((stockout_df["risk_level"] == "HIGH").sum())
    at_risk_batches = expiry_df[expiry_df["expiry_status"].isin(["EXPIRED", "CRITICAL_EXPIRY", "NEAR_EXPIRY"])]
    total_wastage_units = float(expiry_df["potential_wastage_units"].sum())
    total_wastage_value = float(expiry_df["potential_wastage_value_usd"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Critical Shortages",
        critical_count,
        help=f"Hospital-medicine pairs with <= {critical_days:g} days of usable non-expired cover.",
    )
    k2.metric(
        "High-Risk Items",
        high_count,
        help=f"Pairs with > {critical_days:g} and <= {high_days:g} days of predicted cover.",
    )
    k3.metric(
        "Near / Critical Expiry Batches",
        len(at_risk_batches),
        help=f"Batches expiring within {near_expiry_days} days or already expired.",
    )
    k4.metric(
        "Projected FEFO Wastage",
        f"{total_wastage_units:,.0f} units",
        delta=f"${total_wastage_value:,.2f} at risk",
        delta_color="inverse",
        help="Estimated units expiring before predicted FEFO consumption.",
    )

    st.caption(
        "Status Legend: 🔴 `CRITICAL` / `EXPIRED` | 🟠 `HIGH` / `NEAR_EXPIRY` | "
        "🟡 `MODERATE` / `WATCH_WASTAGE` | 🟢 `HEALTHY` / `SAFE`"
    )

    st.divider()
    st.subheader("Hospital-Wise Shortage Summary")
    st.caption("Aggregated shortage counts and lowest remaining days of cover per facility.")
    st.dataframe(hospital_summary_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Medicine Stockout Risk & Days-of-Cover Forecast")
    st.caption(
        "Days of cover = usable non-expired stock divided by predicted daily demand "
        "(60% recent 7-day average + 40% historical average)."
    )
    f_col1, f_col2 = st.columns(2)
    hospital_options = sorted(stockout_df["hospital_name"].dropna().unique().tolist())
    risk_options = ["CRITICAL", "HIGH", "MODERATE", "HEALTHY"]
    with f_col1:
        selected_hospitals = st.multiselect(
            "Filter by Hospital",
            options=hospital_options,
            default=hospital_options,
            key="stockout_hospital_filter",
        )
    with f_col2:
        selected_risks = st.multiselect(
            "Filter by Risk Level",
            options=risk_options,
            default=risk_options,
            key="stockout_risk_filter",
        )

    filtered_stockout = stockout_df[
        stockout_df["hospital_name"].isin(selected_hospitals)
        & stockout_df["risk_level"].isin(selected_risks)
    ]

    stockout_display_cols = [
        "hospital_id",
        "hospital_name",
        "medicine_id",
        "medicine_name",
        "usable_stock",
        "expired_stock",
        "avg_daily_consumption",
        "predicted_daily_demand",
        "trend_pct",
        "trend_direction",
        "days_of_cover",
        "estimated_stockout_date",
        "risk_level",
    ]
    st.dataframe(
        style_status_columns(filtered_stockout[stockout_display_cols], ["risk_level"]),
        width="stretch",
        hide_index=True,
    )

    days_fig = build_days_of_cover_chart(
        filtered_stockout,
        critical_days=critical_days,
        high_days=high_days,
    )
    st.plotly_chart(days_fig, width="stretch")

    st.divider()
    st.subheader("Batch Expiry Risk & FEFO Wastage Estimate")
    st.caption(
        "First Expiry, First Out (FEFO) simulation estimates how much of each batch "
        "will be consumed before expiry. Expired batches are excluded from usable stock."
    )
    e_col1, e_col2 = st.columns(2)
    exp_status_options = ["EXPIRED", "CRITICAL_EXPIRY", "NEAR_EXPIRY", "WATCH_WASTAGE", "SAFE"]
    with e_col1:
        exp_hospitals = st.multiselect(
            "Filter Expiry by Hospital",
            options=hospital_options,
            default=hospital_options,
            key="expiry_hospital_filter",
        )
    with e_col2:
        exp_statuses = st.multiselect(
            "Filter by Expiry Status",
            options=exp_status_options,
            default=["EXPIRED", "CRITICAL_EXPIRY", "NEAR_EXPIRY", "WATCH_WASTAGE"],
            key="expiry_status_filter",
        )

    filtered_expiry = expiry_df[
        expiry_df["hospital_name"].isin(exp_hospitals)
        & expiry_df["expiry_status"].isin(exp_statuses)
    ]
    expiry_display_cols = [
        "batch_id",
        "hospital_id",
        "hospital_name",
        "medicine_name",
        "lot_number",
        "fefo_rank",
        "usable_quantity",
        "expiry_date",
        "days_to_expiry",
        "predicted_daily_demand",
        "estimated_consumed_before_expiry",
        "potential_wastage_units",
        "potential_wastage_value_usd",
        "expiry_status",
    ]
    st.dataframe(
        style_status_columns(filtered_expiry[expiry_display_cols], ["expiry_status"]),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Consumption Trend & Explainable Demand Forecast")
    t_col1, t_col2 = st.columns(2)
    hosp_map = dict(zip(hospitals_df["hospital_id"], hospitals_df["name"]))
    med_map = dict(zip(medicines_df["medicine_id"], medicines_df["name"]))
    with t_col1:
        trend_hosp_id = st.selectbox(
            "Select Hospital",
            options=hospitals_df["hospital_id"].tolist(),
            format_func=lambda hid: f"{hid} — {hosp_map.get(hid, hid)}",
            key="trend_hospital_select",
        )
    with t_col2:
        trend_med_id = st.selectbox(
            "Select Medicine",
            options=medicines_df["medicine_id"].tolist(),
            format_func=lambda mid: f"{mid} — {med_map.get(mid, mid)}",
            key="trend_medicine_select",
        )

    series_df = build_consumption_and_forecast_series(
        consumption_df=consumption_df,
        forecasts_df=forecasts_df,
        hospital_id=trend_hosp_id,
        medicine_id=trend_med_id,
        simulation_date=sim_date,
        forecast_horizon_days=FORECAST_HORIZON_DAYS,
        rolling_window_days=FORECAST_RECENT_WINDOW_DAYS,
    )
    trend_fig = build_consumption_trend_chart(
        series_df=series_df,
        hospital_name=hosp_map.get(trend_hosp_id, trend_hosp_id),
        medicine_name=med_map.get(trend_med_id, trend_med_id),
        simulation_date=sim_date,
    )
    st.plotly_chart(trend_fig, width="stretch")

    selected_forecast = forecasts_df[
        (forecasts_df["hospital_id"] == trend_hosp_id)
        & (forecasts_df["medicine_id"] == trend_med_id)
    ]
    if not selected_forecast.empty:
        st.caption(f"Forecast Calculation: {selected_forecast.iloc[0]['forecast_explanation']}")


def _render_action_engine(
    sim_date,
    critical_days: float,
    high_days: float,
    moderate_days: float,
    safety_buffer_override: int | None,
    receiver_target_days: float,
    planning_horizon_days: int,
) -> None:
    """Render Phase 3 Safe Redistribution & Procurement Action Engine."""
    plan, procurement_df = get_action_engine_plan(
        db_path=DEFAULT_DB_PATH,
        simulation_date=sim_date,
        safety_buffer_days_override=safety_buffer_override,
        receiver_target_days=receiver_target_days,
        planning_horizon_days=planning_horizon_days,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
    )

    recs_df = plan.recommendations
    donor_df = plan.donor_verification
    recv_df = plan.receiver_coverage

    units_redistributed = int(recs_df["recommended_qty"].sum()) if not recs_df.empty else 0
    total_transfer_cost = float(recs_df["estimated_transfer_cost_usd"].sum()) if not recs_df.empty else 0.0
    units_remaining_shortage = int(procurement_df["remaining_shortage_qty"].sum()) if not procurement_df.empty else 0
    units_to_procure = int(procurement_df["recommended_order_qty"].sum()) if not procurement_df.empty else 0
    total_proc_cost = float(procurement_df["estimated_order_cost_usd"].sum()) if not procurement_df.empty else 0.0

    st.info(
        "**Proposal-Only Mode (`PROPOSED`):** All redistribution and procurement outputs are "
        "deterministic Python recommendations subject to human pharmacist/supply-officer approval. "
        "No live inventory or transfer records are executed automatically."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Proposed Transfers",
        len(recs_df),
        help="Number of FEFO-ordered, route-validated transfer proposals.",
    )
    m2.metric(
        "Estimated Units Redistributed",
        f"{units_redistributed:,}",
        delta=f"${total_transfer_cost:,.2f} est. transit",
        help="Total units safely moved from surplus donors without breaching safety buffers.",
    )
    m3.metric(
        "Units Still Requiring Procurement",
        f"{units_remaining_shortage:,}",
        help=f"Net deficit remaining over {planning_horizon_days} days after accounting for transfers.",
    )
    m4.metric(
        "Recommended Order Quantity",
        f"{units_to_procure:,}",
        delta=f"${total_proc_cost:,.2f} est. order cost",
        delta_color="off",
        help="Supplier-ready order quantity (includes supplier minimum order quantities).",
    )

    st.divider()
    st.subheader("Recommended Redistribution Proposals (FEFO & Route-Validated)")
    if recs_df.empty:
        st.warning("No feasible inter-hospital transfers found under current safety-buffer and transit-time rules.")
    else:
        rec_cols = [
            "recommendation_id",
            "status",
            "medicine_name",
            "from_hospital_name",
            "to_hospital_name",
            "batch_id",
            "batch_expiry_date",
            "route_id",
            "transit_hours",
            "estimated_arrival_date",
            "recommended_qty",
            "donor_usable_before",
            "donor_safety_stock",
            "donor_usable_after",
            "reasoning",
        ]
        st.dataframe(
            style_status_columns(recs_df[rec_cols], ["status"]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    col_cov, col_buf = st.columns(2)
    with col_cov:
        st.subheader("Receiving Hospital Shortage Coverage")
        if recv_df.empty:
            st.success("No hospitals currently fall into CRITICAL or HIGH shortage levels.")
        else:
            cov_cols = [
                "hospital_name",
                "medicine_name",
                "risk_level_before",
                "usable_stock_before",
                "initial_deficit_qty",
                "proposed_inbound_qty",
                "remaining_shortage_qty",
                "projected_days_of_cover",
                "coverage_status",
            ]
            st.dataframe(
                style_status_columns(recv_df[cov_cols], ["risk_level_before", "coverage_status"]),
                width="stretch",
                hide_index=True,
            )

    with col_buf:
        st.subheader("Donor Safety-Buffer Verification")
        show_all_donors = st.checkbox(
            "Show all hospital-medicine pairs (uncheck to show surplus/active donors only)",
            value=False,
            key="show_all_donors",
        )
        filtered_donors = donor_df if show_all_donors else donor_df[donor_df["max_transferable_qty"] > 0]
        donor_cols = [
            "hospital_name",
            "medicine_name",
            "usable_stock",
            "safety_buffer_days",
            "donor_safety_stock",
            "max_transferable_qty",
            "proposed_outbound_qty",
            "projected_remaining_stock",
            "meets_safety_buffer",
            "buffer_preserved",
        ]
        st.dataframe(filtered_donors[donor_cols], width="stretch", hide_index=True)
        if not donor_df.empty and bool(donor_df["buffer_preserved"].all()):
            st.caption("Verified: 100% of donors remain at or above their required safety buffer.")

    st.divider()
    st.subheader(f"Procurement Recommendations ({planning_horizon_days}-Day Planning Horizon)")
    if procurement_df.empty:
        st.success("No external procurement required over the selected planning horizon after redistribution.")
    else:
        proc_cols = [
            "procurement_id",
            "hospital_name",
            "medicine_name",
            "usable_stock",
            "incoming_transfer_qty",
            "outbound_transfer_qty",
            "projected_stock_after_transfers",
            "gross_horizon_demand",
            "remaining_shortage_qty",
            "recommended_order_qty",
            "supplier_name",
            "avg_lead_time_days",
            "expected_delivery_date",
            "estimated_order_cost_usd",
            "explanation",
        ]
        st.dataframe(procurement_df[proc_cols], width="stretch", hide_index=True)


def _render_crisis_simulation(
    sim_date,
    critical_days: float,
    high_days: float,
    moderate_days: float,
    near_expiry_days: int,
    critical_expiry_days: int,
    safety_buffer_override: int | None,
    receiver_target_days: float,
    planning_horizon_days: int,
) -> None:
    """Render Phase 4 Crisis Simulation, Demo Presets & Decision Explainer."""
    st.info(
        "**Simulation & Proposal Notice:** Crisis simulations run strictly on temporary in-memory "
        "copies without changing original SQLite inventory. Results are hypothetical stress tests "
        "(not real-world clinical forecasts), and all proposed actions require human approval."
    )

    medicines_df = fetch_table_df("medicines", DEFAULT_DB_PATH)
    batches_df = fetch_table_df("inventory_batches", DEFAULT_DB_PATH)
    hospitals_df = fetch_table_df("hospitals", DEFAULT_DB_PATH)
    med_names = dict(zip(medicines_df["medicine_id"], medicines_df["name"]))
    hosp_names = dict(zip(hospitals_df["hospital_id"], hospitals_df["name"]))

    # Initialize session state defaults for crisis controls and demo presets
    if "crisis_surge_pct" not in st.session_state:
        _reset_crisis_state_to_baseline()
    if "active_demo_preset" not in st.session_state:
        st.session_state["active_demo_preset"] = DEMO_PRESETS[0].name

    # Predefined Demo Scenario Presets (Phase 5) resolved dynamically from current data
    active_presets = build_demo_presets(
        batches_df=batches_df,
        medicines_df=medicines_df,
        hospitals_df=hospitals_df,
        simulation_date=sim_date,
    )
    active_preset_map = {p.name: p for p in active_presets}

    st.subheader("Demo Scenario Presets")
    p_col1, p_col2, p_col3 = st.columns([3, 1.2, 1.2])
    preset_names = [p.name for p in active_presets]
    with p_col1:
        selected_preset_name = st.selectbox(
            "Choose a Predefined Demo Scenario",
            options=preset_names,
            index=preset_names.index(st.session_state["active_demo_preset"])
            if st.session_state["active_demo_preset"] in preset_names
            else 0,
            key="demo_preset_select",
        )
        st.caption(active_preset_map[selected_preset_name].description)
    with p_col2:
        st.write("")
        st.write("")
        if st.button("Load & Run Preset", type="primary", width="stretch"):
            chosen_preset = active_preset_map[selected_preset_name]
            _apply_crisis_scenario_to_state(chosen_preset.scenario, chosen_preset.name)
            st.rerun()
    with p_col3:
        st.write("")
        st.write("")
        if st.button("Return to Baseline", width="stretch"):
            _reset_crisis_state_to_baseline()
            st.rerun()

    st.divider()
    st.subheader("Custom Crisis Controls")
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    with c_ctrl1:
        surge_pct = st.slider(
            "Demand Surge (%)",
            min_value=0,
            max_value=MAX_DEMAND_SURGE_PCT,
            value=int(st.session_state["crisis_surge_pct"]),
            step=10,
            key="widget_crisis_surge_pct",
            help="Percentage increase applied to historical daily consumption in simulation.",
        )
        surge_med_choice = st.selectbox(
            "Surge Target Medicine",
            options=["ALL"] + medicines_df["medicine_id"].tolist(),
            format_func=lambda m: "All Medicines (Network-Wide)" if m == "ALL" else f"{m} — {med_names.get(m, m)}",
            key="widget_crisis_surge_med",
        )

    with c_ctrl2:
        delay_days = st.slider(
            "Delivery Delay (days)",
            min_value=0.0,
            max_value=float(MAX_DELIVERY_DELAY_DAYS),
            value=float(st.session_state["crisis_delay_days"]),
            step=0.5,
            key="widget_crisis_delay_days",
            help="Adds transit delay to inter-hospital routes and external supplier lead times.",
        )
        st.caption(
            f"Adds +{delay_days * 24.0:.0f}h to inter-hospital routes and "
            f"+{int(-(-delay_days // 1)) if delay_days > 0 else 0}d to supplier lead times."
        )

    with c_ctrl3:
        recall_med_choice = st.selectbox(
            "Recall Medicine",
            options=["NONE"] + medicines_df["medicine_id"].tolist(),
            format_func=lambda m: "No Recall" if m == "NONE" else f"{m} — {med_names.get(m, m)}",
            key="widget_crisis_recall_med",
        )
        if recall_med_choice == "NONE":
            recall_batch_choice = "ALL_BATCHES"
            st.selectbox(
                "Recall Batch (Optional)",
                options=["ALL_BATCHES"],
                format_func=lambda _: "Select a medicine above to pick a batch",
                disabled=True,
                key="widget_crisis_recall_batch_disabled",
            )
        else:
            med_batches = batches_df[batches_df["medicine_id"] == recall_med_choice].sort_values("expiry_date")
            batch_labels = {
                r.batch_id: (
                    f"{r.batch_id} ({hosp_names.get(r.hospital_id, r.hospital_id)}, "
                    f"qty {r.quantity}, exp {r.expiry_date})"
                )
                for r in med_batches.itertuples(index=False)
            }
            recall_batch_choice = st.selectbox(
                "Recall Batch (Optional)",
                options=["ALL_BATCHES"] + med_batches["batch_id"].tolist(),
                format_func=lambda b: "All Batches of Selected Medicine" if b == "ALL_BATCHES" else batch_labels.get(b, b),
                key="widget_crisis_recall_batch",
            )

    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    with btn_col1:
        if st.button("Run Crisis Simulation", type="primary", width="stretch"):
            st.session_state["crisis_surge_pct"] = int(surge_pct)
            st.session_state["crisis_surge_med"] = surge_med_choice
            st.session_state["crisis_delay_days"] = float(delay_days)
            st.session_state["crisis_recall_med"] = recall_med_choice
            st.session_state["crisis_recall_batch"] = recall_batch_choice
            st.session_state["active_demo_preset"] = "Custom Scenario"
            st.session_state["crisis_active_scenario"] = CrisisScenario(
                demand_surge_pct=float(surge_pct),
                delivery_delay_days=float(delay_days),
                surge_medicine_id=None if surge_med_choice == "ALL" else surge_med_choice,
                recalled_medicine_id=None if recall_med_choice == "NONE" else recall_med_choice,
                recalled_batch_id=None if (recall_med_choice == "NONE" or recall_batch_choice == "ALL_BATCHES") else recall_batch_choice,
            )

    with btn_col2:
        if st.button("Reset Simulation", width="stretch"):
            _reset_crisis_state_to_baseline()
            st.rerun()

    active_scenario: CrisisScenario = st.session_state["crisis_active_scenario"]
    result = run_crisis_simulation(
        scenario=active_scenario,
        db_path=DEFAULT_DB_PATH,
        simulation_date=sim_date,
        critical_days=critical_days,
        high_days=high_days,
        moderate_days=moderate_days,
        near_expiry_days=near_expiry_days,
        critical_expiry_days=critical_expiry_days,
        safety_buffer_override=safety_buffer_override,
        receiver_target_days=receiver_target_days,
        planning_horizon_days=planning_horizon_days,
    )

    st.caption(
        f"**Active Scenario:** `{st.session_state['active_demo_preset']}` | "
        f"Demand Surge: `+{active_scenario.demand_surge_pct:.0f}%` "
        f"({'All Medicines' if not active_scenario.surge_medicine_id else active_scenario.surge_medicine_id}) | "
        f"Delivery Delay: `+{active_scenario.effective_transport_delay_hours():.0f}h` routes / "
        f"`+{active_scenario.effective_supplier_delay_days()}d` suppliers | "
        f"Recall: `{active_scenario.recalled_batch_id or active_scenario.recalled_medicine_id or 'None'}`"
    )

    comp = result.comparison_metrics
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Critical Shortages",
        comp["critical_shortages"]["crisis"],
        delta=f"{comp['critical_shortages']['delta']:+d} vs baseline ({comp['critical_shortages']['baseline']})",
        delta_color="inverse",
        help="Hospital-medicine pairs at CRITICAL shortage level under the active scenario.",
    )
    k2.metric(
        "Projected Wastage (units)",
        f"{comp['projected_wastage_units']['crisis']:,.1f}",
        delta=f"{comp['projected_wastage_units']['delta']:+.1f} vs baseline",
        delta_color="inverse",
        help="Estimated units expiring before FEFO consumption.",
    )
    k3.metric(
        "Units Redistributed",
        f"{comp['units_redistributed']['crisis']:,}",
        delta=f"{comp['units_redistributed']['delta']:+d} vs baseline",
        help="Proposed transfer units meeting donor safety-buffer and arrival-time constraints.",
    )
    k4.metric(
        "Procurement Order (units)",
        f"{comp['recommended_order_units']['crisis']:,}",
        delta=f"{comp['recommended_order_units']['delta']:+d} vs baseline",
        delta_color="inverse",
        help="Recommended external supplier order units after feasible transfers.",
    )
    k5.metric(
        "Recalled Units",
        f"{comp['recalled_units']['crisis']:,}",
        delta=f"Usable stock {comp['total_usable_stock']['delta']:+,d}",
        help="Units quarantined in simulation due to medicine/batch recall.",
    )

    st.divider()
    st.subheader("Baseline vs. Crisis Comparison by Hospital")
    st.dataframe(result.hospital_comparison, width="stretch", hide_index=True)

    if not result.delayed_delivery_impacts.empty:
        st.subheader("Delayed Delivery Stockout Risks")
        st.dataframe(result.delayed_delivery_impacts, width="stretch", hide_index=True)

    if not result.recalled_batches.empty:
        st.subheader("Recalled / Quarantined Batches (Excluded from Simulated Stock)")
        st.dataframe(result.recalled_batches, width="stretch", hide_index=True)

    st.divider()
    c_red, c_proc = st.columns(2)
    with c_red:
        st.subheader("Updated Redistribution Proposals")
        recs = result.crisis.redistribution.recommendations
        if recs.empty:
            st.warning("No feasible redistribution transfers under this crisis scenario.")
        else:
            rec_view = recs[
                [
                    "recommendation_id",
                    "status",
                    "medicine_name",
                    "from_hospital_name",
                    "to_hospital_name",
                    "batch_id",
                    "recommended_qty",
                    "transit_hours",
                    "estimated_arrival_date",
                ]
            ]
            st.dataframe(
                style_status_columns(rec_view, ["status"]),
                width="stretch",
                hide_index=True,
            )
    with c_proc:
        st.subheader("Updated Procurement Requirements")
        procs = result.crisis.procurement
        if procs.empty:
            st.success("No procurement required under this scenario.")
        else:
            st.dataframe(
                procs[
                    [
                        "procurement_id",
                        "hospital_name",
                        "medicine_name",
                        "remaining_shortage_qty",
                        "recommended_order_qty",
                        "supplier_name",
                        "expected_delivery_date",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.subheader("Executive Decision Summary (AI / Template Explainer)")
    use_llm = st.checkbox(
        "Use external Gemini API if GEMINI_API_KEY is configured (optional; falls back to offline template)",
        value=False,
        key="use_llm_explainer",
    )
    report = generate_decision_explanation(result=result, use_llm=use_llm)
    st.caption(f"Explainer Mode: `{report.mode}`")
    st.markdown(report.summary_markdown)
    st.info(report.disclaimer)


def _render_phase1_explorer(sim_date) -> None:
    """Render Phase 1 SQLite foundation summary and raw table explorer."""
    counts = fetch_table_counts(DEFAULT_DB_PATH)
    kpi_cols = st.columns(len(ALL_TABLES))
    labels = {
        "hospitals": "Hospitals",
        "medicines": "Medicines",
        "suppliers": "Suppliers",
        "transport_routes": "Transport Routes",
        "inventory_batches": "Inventory Batches",
        "daily_consumption": "Consumption Logs",
        "transfer_log": "Transfer Log",
    }
    for col, table_name in zip(kpi_cols, ALL_TABLES):
        col.metric(labels[table_name], counts[table_name])

    st.divider()
    st.subheader("Seeded Scenario Verification (Calculated from SQLite)")

    health = compute_phase1_health_summary(
        db_path=DEFAULT_DB_PATH,
        simulation_date=sim_date,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Shortage Alerts (<= 3d)", len(health["shortages"]))
    c2.metric("Transferable Surplus Pairs (>= 21d)", len(health["surplus"]))
    c3.metric("Near-Expiry Batches (<= 30d)", len(health["near_expiry"]))

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Predicted Shortage Candidates**")
        st.dataframe(
            health["shortages"][
                ["hospital_id", "name_hospital", "name_medicine", "total_stock", "avg_daily_usage", "days_of_cover"]
            ],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Near-Expiry Batches**")
        st.dataframe(
            health["near_expiry"][
                ["batch_id", "name_hospital", "name_medicine", "quantity", "expiry_date", "days_to_expiry"]
            ],
            width="stretch",
            hide_index=True,
        )

    with col_right:
        st.markdown("**Transferable Surplus Candidates**")
        st.dataframe(
            health["surplus"][
                ["hospital_id", "name_hospital", "name_medicine", "total_stock", "avg_daily_usage", "days_of_cover"]
            ],
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Facility Consumption Profiles**")
        st.dataframe(
            health["facility_patterns"],
            width="stretch",
            hide_index=True,
        )

    consumption_df = fetch_table_df("daily_consumption", DEFAULT_DB_PATH)
    hospitals_df = fetch_table_df("hospitals", DEFAULT_DB_PATH)
    daily_totals = (
        consumption_df.groupby(["consumption_date", "hospital_id"], as_index=False)["units_used"]
        .sum()
        .merge(hospitals_df[["hospital_id", "name", "consumption_profile"]], on="hospital_id")
    )
    daily_totals["facility"] = daily_totals["name"] + " (" + daily_totals["consumption_profile"] + ")"
    fig = px.line(
        daily_totals,
        x="consumption_date",
        y="units_used",
        color="facility",
        title="Simulated Total Daily Medicine Consumption by Facility",
        labels={"consumption_date": "Date", "units_used": "Total Units Used", "facility": "Hospital Profile"},
    )
    st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("SQLite Database Explorer")

    tabs = st.tabs([labels[t] for t in ALL_TABLES])
    for tab, table_name in zip(tabs, ALL_TABLES):
        with tab:
            df = fetch_table_df(table_name, DEFAULT_DB_PATH)
            st.dataframe(df, width="stretch", hide_index=True)


def _render_about_how_it_works() -> None:
    """Render judge-friendly documentation explaining MediSentinel AI in plain English."""
    st.subheader("About MediSentinel AI")
    st.markdown(
        """
        **MediSentinel AI** is an explainable healthcare supply-chain intelligence platform designed to help
        hospital networks prevent life-saving medicine shortages, minimize batch expiry waste, and coordinate
        safe stock sharing during normal operations and supply-chain emergencies.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            #### 1. The Problem Being Solved
            Hospitals frequently face an avoidable paradox: one facility runs critically low on essential
            medicines (such as Insulin or IV antibiotics) while a nearby hospital in the same regional
            network holds surplus stock—or loses batches to expiry. Manual spreadsheets react too late.

            #### 2. End-to-End System Workflow
            1. **Ingest Network State:** Reads hospital profiles, medicine catalogs, batch expiry dates,
               daily usage logs, transport routes, and supplier lead times from SQLite.
            2. **Forecast & Risk Scoring:** Predicts near-term demand, days of usable cover, and FEFO
               batch wastage.
            3. **Action Planning:** Proposes safe inter-hospital transfers first, then calculates
               remaining external supplier orders.
            4. **Crisis Stress-Testing:** Simulates surges, delivery delays, and batch recalls on
               isolated in-memory copies.
            5. **Human-Approved Decisions:** Presents a plain-English briefing grounded strictly in
               verified Python calculations.
            """
        )

        st.markdown(
            """
            #### 3. How Shortage Prediction Works
            - **Usable Stock Only:** Expired batches (`expiry_date < simulation_date`) are never counted.
            - **Explainable Demand Forecast:** Combines recent usage (60% weight on the last 7 days) with
              the overall historical average (40% weight) so sudden consumption climbs are caught early.
            - **Days of Cover & Risk:** `Usable Stock / Predicted Daily Demand` estimates the exact stockout
              date and classifies risk as **CRITICAL** (<= 3d), **HIGH** (<= 7d), **MODERATE** (<= 14d),
              or **HEALTHY** (> 14d).

            #### 4. How FEFO Expiry Analysis Works
            - Batches are ranked using **FEFO (First Expiry, First Out)**—earliest expiring stock is used first.
            - By comparing each batch's remaining shelf life against predicted daily demand, MediSentinel AI
              estimates how many units will be consumed in time versus **potential wastage** (`units` and `$`).
            """
        )

    with col2:
        st.markdown(
            """
            #### 5. How Safe Redistribution Works
            - **Donor Protection:** Each donor keeps a **Safety Stock** (`Predicted Daily Demand × Safety Buffer Days`).
              Only excess stock above that safety buffer can be proposed for transfer.
            - **Operational Checks:** Proposals require an active transport route, cold-chain support when
              required, FEFO batch priority, and arrival **before** the receiving hospital's stockout date.
            - **Proposal Only:** Every transfer is labeled `PROPOSED` and never executes automatically.

            #### 6. How Procurement Is Calculated
            - Looks at each facility's demand over the configurable planning horizon (default 14 days).
            - Projects post-redistribution stock (`Current Usable + Inbound Transfers - Outbound Transfers`)
              so inventory is never double-counted.
            - Matches the fastest reliable eligible supplier and applies supplier Minimum Order Quantities (MOQ).

            #### 7. How Crisis Simulation Works
            - Runs on temporary in-memory copies for **Demand Surges**, **Delivery Delays**, **Medicine/Batch
              Recalls**, or **Combined Crises**—never modifying the underlying SQLite database.

            #### 8. How the Offline Decision Explainer Works
            - Extracts verified numbers directly from Python outputs into a **Deterministic Template Explainer**
              that works 100% offline with zero paid APIs. Optional Gemini narration strictly summarizes those
              same verified numbers without inventing quantities.

            #### 9. Limitations & Human Approval Requirements
            - Uses **100% simulated operational data** (zero real patient records).
            - **Not clinically validated**; models direct single-hop routes and static historical patterns.
            - **Human-in-the-Loop:** Pharmacists and supply-chain coordinators must review and approve every
              redistribution transfer and purchase order.
            """
        )


def main() -> None:
    """Render the MediSentinel AI Streamlit application."""
    if "simulation_date" not in st.session_state:
        st.session_state["simulation_date"] = DEFAULT_SIMULATION_DATE
    if "random_seed" not in st.session_state:
        st.session_state["random_seed"] = DEFAULT_RANDOM_SEED

    # Ensure database exists on first launch without overwriting existing data
    ensure_database_seeded(
        db_path=DEFAULT_DB_PATH,
        simulation_date=st.session_state["simulation_date"],
        seed=st.session_state["random_seed"],
    )

    with st.sidebar:
        st.header("Simulation & Demo Controls")
        st.caption("Configure date, seed, thresholds, or reset demo state.")

        selected_date = st.date_input(
            "Simulation Date",
            value=st.session_state["simulation_date"],
        )
        selected_seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=999999,
            value=int(st.session_state["random_seed"]),
            step=1,
        )

        if st.button("Reset Demo Data", type="primary", width="stretch"):
            st.session_state["simulation_date"] = selected_date
            st.session_state["random_seed"] = int(selected_seed)
            counts = generate_and_seed_database(
                db_path=DEFAULT_DB_PATH,
                simulation_date=selected_date,
                seed=int(selected_seed),
            )
            _reset_crisis_state_to_baseline()
            st.success(
                f"Demo database reset cleanly ({sum(counts.values())} rows across {len(counts)} tables; zero duplicates)."
            )

        with st.expander("Risk Thresholds (Phase 2)", expanded=False):
            critical_days = st.number_input(
                "Critical Shortage (<= days)",
                min_value=1.0,
                max_value=14.0,
                value=float(CRITICAL_SHORTAGE_DAYS),
                step=0.5,
            )
            high_days = st.number_input(
                "High Shortage (<= days)",
                min_value=float(critical_days),
                max_value=21.0,
                value=max(float(HIGH_SHORTAGE_DAYS), float(critical_days)),
                step=0.5,
            )
            moderate_days = st.number_input(
                "Moderate Shortage (<= days)",
                min_value=float(high_days),
                max_value=45.0,
                value=max(float(MODERATE_SHORTAGE_DAYS), float(high_days)),
                step=1.0,
            )
            critical_expiry_days = int(
                st.number_input(
                    "Critical Expiry Window (days)",
                    min_value=1,
                    max_value=30,
                    value=int(CRITICAL_EXPIRY_DAYS),
                    step=1,
                )
            )
            near_expiry_days = int(
                st.number_input(
                    "Near-Expiry Window (days)",
                    min_value=critical_expiry_days,
                    max_value=90,
                    value=max(int(NEAR_EXPIRY_DAYS), critical_expiry_days),
                    step=5,
                )
            )

        with st.expander("Action Engine Parameters (Phase 3)", expanded=False):
            use_buffer_override = st.checkbox(
                "Override Hospital Safety Buffer Days",
                value=False,
            )
            safety_buffer_override: int | None = None
            if use_buffer_override:
                safety_buffer_override = int(
                    st.number_input(
                        "Donor Safety Buffer (days)",
                        min_value=1,
                        max_value=30,
                        value=int(DEFAULT_SAFETY_BUFFER_DAYS),
                        step=1,
                    )
                )
            receiver_target_days = float(
                st.number_input(
                    "Receiver Target Cover (days)",
                    min_value=3.0,
                    max_value=30.0,
                    value=float(DEFAULT_RECEIVER_TARGET_DAYS),
                    step=1.0,
                )
            )
            planning_horizon_days = int(
                st.number_input(
                    "Procurement Planning Horizon (days)",
                    min_value=7,
                    max_value=45,
                    value=int(DEFAULT_PROCUREMENT_HORIZON_DAYS),
                    step=1,
                )
            )

        st.divider()
        st.info(
            "Guardrail: 100% simulated hospital supply-chain data only (no patient records). "
            "All calculations are deterministic Python; proposals require human approval."
        )

    st.title("MediSentinel AI — Healthcare Supply-Chain Intelligence")
    st.caption(
        f"SQLite Store: `{DEFAULT_DB_PATH.name}` | "
        f"Simulation Date: `{st.session_state['simulation_date']}` | "
        f"Seed: `{st.session_state['random_seed']}` | "
        f"Active View: Operational Proposals & Decision Support"
    )

    tab_predictive, tab_action, tab_crisis, tab_data, tab_about = st.tabs(
        [
            "📊 Predictive Intelligence",
            "🚚 Redistribution & Procurement",
            "🚨 Crisis Simulation & Explainer",
            "🗄️ Network Data & SQLite Explorer",
            "ℹ️ About / How It Works",
        ]
    )

    with tab_predictive:
        _render_predictive_intelligence(
            sim_date=st.session_state["simulation_date"],
            critical_days=critical_days,
            high_days=high_days,
            moderate_days=moderate_days,
            near_expiry_days=near_expiry_days,
            critical_expiry_days=critical_expiry_days,
        )

    with tab_action:
        _render_action_engine(
            sim_date=st.session_state["simulation_date"],
            critical_days=critical_days,
            high_days=high_days,
            moderate_days=moderate_days,
            safety_buffer_override=safety_buffer_override,
            receiver_target_days=receiver_target_days,
            planning_horizon_days=planning_horizon_days,
        )

    with tab_crisis:
        _render_crisis_simulation(
            sim_date=st.session_state["simulation_date"],
            critical_days=critical_days,
            high_days=high_days,
            moderate_days=moderate_days,
            near_expiry_days=near_expiry_days,
            critical_expiry_days=critical_expiry_days,
            safety_buffer_override=safety_buffer_override,
            receiver_target_days=receiver_target_days,
            planning_horizon_days=planning_horizon_days,
        )

    with tab_data:
        _render_phase1_explorer(sim_date=st.session_state["simulation_date"])

    with tab_about:
        _render_about_how_it_works()


if __name__ == "__main__":
    main()

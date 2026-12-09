"""Reusable Plotly charts for MediSentinel AI Phase 2 Predictive Intelligence."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


RISK_COLOR_MAP: dict[str, str] = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MODERATE": "#d97706",
    "HEALTHY": "#16a34a",
}


def build_days_of_cover_chart(
    stockout_df: pd.DataFrame,
    critical_days: float,
    high_days: float,
    max_items: int = 20,
) -> go.Figure:
    """Create a horizontal bar chart of predicted days of cover color-coded by risk level."""
    finite_df = stockout_df[np.isfinite(stockout_df["days_of_cover"])].copy()
    if finite_df.empty:
        fig = go.Figure()
        fig.update_layout(title="Days of Cover by Hospital & Medicine (No finite demand data)")
        return fig

    plot_df = finite_df.sort_values("days_of_cover", ascending=True).head(max_items).copy()
    plot_df["item_label"] = plot_df["hospital_id"] + " | " + plot_df["medicine_name"]
    # Reverse order so the lowest days_of_cover appears at the top of the horizontal bar chart
    plot_df = plot_df.iloc[::-1]

    fig = px.bar(
        plot_df,
        x="days_of_cover",
        y="item_label",
        color="risk_level",
        orientation="h",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": ["CRITICAL", "HIGH", "MODERATE", "HEALTHY"]},
        hover_data={
            "hospital_name": True,
            "medicine_name": True,
            "usable_stock": True,
            "predicted_daily_demand": True,
            "estimated_stockout_date": True,
            "item_label": False,
        },
        labels={
            "days_of_cover": "Predicted Days of Cover",
            "item_label": "Facility | Medicine",
            "risk_level": "Risk Level",
        },
        title=f"Lowest {len(plot_df)} Medicine Cover Horizons (Usable Stock / Predicted Demand)",
    )

    fig.add_vline(
        x=critical_days,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Critical ({critical_days:g}d)",
        annotation_position="top right",
    )
    fig.add_vline(
        x=high_days,
        line_dash="dot",
        line_color="#ea580c",
        annotation_text=f"High ({high_days:g}d)",
        annotation_position="top right",
    )
    fig.update_layout(
        height=max(420, 26 * len(plot_df) + 120),
        margin=dict(l=10, r=20, t=50, b=40),
        legend_title_text="Shortage Risk",
    )
    return fig


def build_consumption_trend_chart(
    series_df: pd.DataFrame,
    hospital_name: str,
    medicine_name: str,
    simulation_date: date,
) -> go.Figure:
    """Create a Plotly line chart showing historical usage, rolling avg, and demand forecast."""
    if series_df.empty:
        fig = go.Figure()
        fig.update_layout(title=f"Consumption Trend — {hospital_name} | {medicine_name}")
        return fig

    color_map = {
        "Historical Daily Usage": "#64748b",
        "7-Day Rolling Avg": "#2563eb",
        "Predicted Daily Demand": "#dc2626",
    }

    fig = px.line(
        series_df,
        x="date",
        y="units",
        color="series",
        color_discrete_map=color_map,
        markers=True,
        labels={
            "date": "Date",
            "units": "Units / Day",
            "series": "Series",
        },
        title=f"Consumption Trend & 14-Day Forecast — {hospital_name} | {medicine_name}",
    )

    for trace in fig.data:
        if trace.name == "Predicted Daily Demand":
            trace.update(line=dict(dash="dash", width=3))
        elif trace.name == "7-Day Rolling Avg":
            trace.update(line=dict(width=3))
        else:
            trace.update(opacity=0.65)

    fig.add_vline(
        x=simulation_date.isoformat(),
        line_dash="dot",
        line_color="#0f172a",
    )
    fig.add_annotation(
        x=simulation_date.isoformat(),
        y=1.02,
        yref="paper",
        text=f"Sim Date ({simulation_date.isoformat()})",
        showarrow=False,
        font=dict(size=11),
    )
    fig.update_layout(
        height=400,
        margin=dict(l=10, r=20, t=60, b=40),
        legend_title_text="",
    )
    return fig

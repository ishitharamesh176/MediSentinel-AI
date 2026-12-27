"""Unit tests for ui/charts.py."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.charts import build_consumption_trend_chart, build_days_of_cover_chart

TEST_SIM_DATE = date(2026, 12, 9)


def test_build_days_of_cover_chart_normal_and_max_items() -> None:
    """Bar chart renders finite items capped by max_items with threshold vlines."""
    rows = [
        {
            "hospital_id": f"H{i}",
            "hospital_name": f"Hospital {i}",
            "medicine_name": f"Medicine {i}",
            "days_of_cover": float(i + 1),
            "risk_level": "CRITICAL" if i < 2 else ("HIGH" if i < 5 else "HEALTHY"),
            "usable_stock": 10 * (i + 1),
            "predicted_daily_demand": 10.0,
            "estimated_stockout_date": (TEST_SIM_DATE + timedelta(days=i + 1)).isoformat(),
        }
        for i in range(6)
    ]
    rows.append(
        {
            "hospital_id": "H_INF",
            "hospital_name": "Zero Demand Hosp",
            "medicine_name": "Unused Med",
            "days_of_cover": np.inf,
            "risk_level": "HEALTHY",
            "usable_stock": 20,
            "predicted_daily_demand": 0.0,
            "estimated_stockout_date": None,
        }
    )
    stockout_df = pd.DataFrame(rows)

    fig = build_days_of_cover_chart(stockout_df, critical_days=3.0, high_days=7.0, max_items=4)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    total_bars = sum(len(trace.x) for trace in fig.data)
    assert total_bars == 4  # Infinite row excluded and capped at max_items=4
    assert len(fig.layout.shapes) == 2  # Critical and High vertical lines


def test_build_days_of_cover_chart_empty_or_infinite() -> None:
    """Bar chart returns a valid placeholder Figure when no finite demand rows exist."""
    inf_df = pd.DataFrame([{"days_of_cover": np.inf}])
    fig = build_days_of_cover_chart(inf_df, critical_days=3.0, high_days=7.0)
    assert isinstance(fig, go.Figure)
    assert "No finite demand data" in str(fig.layout.title.text)


def test_build_consumption_trend_chart_normal_and_empty() -> None:
    """Line chart renders historical, rolling avg, and dashed forecast traces safely."""
    series_df = pd.DataFrame(
        [
            {"date": TEST_SIM_DATE - timedelta(days=1), "units": 10.0, "series": "Historical Daily Usage"},
            {"date": TEST_SIM_DATE, "units": 12.0, "series": "Historical Daily Usage"},
            {"date": TEST_SIM_DATE - timedelta(days=1), "units": 10.0, "series": "7-Day Rolling Avg"},
            {"date": TEST_SIM_DATE, "units": 11.0, "series": "7-Day Rolling Avg"},
            {"date": TEST_SIM_DATE + timedelta(days=1), "units": 11.5, "series": "Predicted Daily Demand"},
            {"date": TEST_SIM_DATE + timedelta(days=2), "units": 11.5, "series": "Predicted Daily Demand"},
        ]
    )
    fig = build_consumption_trend_chart(
        series_df=series_df,
        hospital_name="Metro General",
        medicine_name="Insulin",
        simulation_date=TEST_SIM_DATE,
    )
    assert isinstance(fig, go.Figure)
    trace_map = {t.name: t for t in fig.data}
    assert set(trace_map.keys()) == {
        "Historical Daily Usage",
        "7-Day Rolling Avg",
        "Predicted Daily Demand",
    }
    assert trace_map["Predicted Daily Demand"].line.dash == "dash"
    assert len(fig.layout.shapes) == 1  # Simulation date vertical line

    empty_fig = build_consumption_trend_chart(
        series_df=pd.DataFrame(),
        hospital_name="Metro General",
        medicine_name="Insulin",
        simulation_date=TEST_SIM_DATE,
    )
    assert isinstance(empty_fig, go.Figure)
    assert len(empty_fig.data) == 0

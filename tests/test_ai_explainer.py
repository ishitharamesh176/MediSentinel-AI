"""Unit tests for src/ai_explainer.py."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from src.ai_explainer import generate_decision_explanation
from src.crisis_simulator import CrisisScenario, run_crisis_simulation
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def test_template_explainer_works_without_api_key_and_uses_calculated_results(
    tmp_path: Path, monkeypatch
) -> None:
    """Template explainer runs offline without API keys and embeds exact Python numbers."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    test_db = tmp_path / "test_explainer.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)

    scenario = CrisisScenario(demand_surge_pct=50.0, delivery_delay_days=1.0)
    sim_result = run_crisis_simulation(
        scenario=scenario,
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
    )

    # Even if use_llm=True with no key, it must cleanly fall back to template mode
    report = generate_decision_explanation(result=sim_result, use_llm=True, api_key=None)

    assert "Deterministic Template Explainer" in report.mode
    assert "human approval" in report.disclaimer.lower()
    assert len(report.sections) == 7

    # Grounded facts and summary markdown must reflect actual calculated metrics
    crit_crisis = sim_result.crisis.metrics["critical_shortages"]
    crit_base = sim_result.baseline.metrics["critical_shortages"]
    assert report.grounded_facts["metrics"]["critical_shortages"] == crit_crisis
    assert f"{crit_base} -> **{crit_crisis}**" in report.summary_markdown
    assert "Metro General Trauma Center" in report.summary_markdown
    assert "safety buffer" in report.summary_markdown.lower()

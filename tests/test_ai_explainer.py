"""Unit tests for src/ai_explainer.py."""

from __future__ import annotations

import json
import urllib.error
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

from src.ai_explainer import generate_decision_explanation
from src.crisis_simulator import CrisisScenario, run_crisis_simulation
from src.simulator import generate_and_seed_database

TEST_SIM_DATE = date(2026, 12, 9)


def _build_sample_sim_result(tmp_path: Path):
    test_db = tmp_path / "test_explainer.db"
    generate_and_seed_database(db_path=test_db, simulation_date=TEST_SIM_DATE, seed=42)
    scenario = CrisisScenario(demand_surge_pct=50.0, delivery_delay_days=1.0)
    return run_crisis_simulation(
        scenario=scenario,
        db_path=test_db,
        simulation_date=TEST_SIM_DATE,
    )


def test_template_explainer_works_without_api_key_and_uses_calculated_results(
    tmp_path: Path, monkeypatch
) -> None:
    """Template explainer runs offline without API keys and embeds exact Python numbers."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sim_result = _build_sample_sim_result(tmp_path)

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


def test_gemini_narrative_mocked_success_uses_grounded_payload(
    tmp_path: Path, monkeypatch
) -> None:
    """Mocked Gemini success returns LLM narrative without making any real API calls."""
    sim_result = _build_sample_sim_result(tmp_path)
    captured_requests: list = []

    fake_response_body = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "Mocked briefing: Metro General Trauma Center faces "
                                    f"{sim_result.crisis.metrics['critical_shortages']} critical shortages. "
                                    "All proposals require human approval."
                                )
                            }
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_response_body
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    def fake_urlopen(req, timeout=12):
        captured_requests.append((req, timeout))
        return mock_resp

    monkeypatch.setattr("src.ai_explainer.urllib.request.urlopen", fake_urlopen)

    report = generate_decision_explanation(
        result=sim_result,
        use_llm=True,
        api_key="test-fake-gemini-key",
    )

    assert len(captured_requests) == 1
    sent_req, sent_timeout = captured_requests[0]
    assert sent_timeout == 12
    assert "generativelanguage.googleapis.com" in sent_req.full_url
    assert "test-fake-gemini-key" in sent_req.full_url
    body = json.loads(sent_req.data.decode("utf-8"))
    prompt_text = body["contents"][0]["parts"][0]["text"]
    assert "VERIFIED_FACTS_JSON" in prompt_text
    assert "Metro General Trauma Center" in prompt_text

    assert "LLM-Assisted Narrative" in report.mode
    assert "Mocked briefing:" in report.summary_markdown
    assert "human approval" in report.disclaimer.lower()
    assert report.grounded_facts["metrics"]["critical_shortages"] == sim_result.crisis.metrics["critical_shortages"]


def test_gemini_narrative_falls_back_on_error_or_malformed_response(
    tmp_path: Path, monkeypatch
) -> None:
    """Network errors, invalid JSON, or empty candidates fall back cleanly to template mode."""
    sim_result = _build_sample_sim_result(tmp_path)

    def raise_url_error(req, timeout=12):
        raise urllib.error.URLError("Simulated network failure")

    monkeypatch.setattr("src.ai_explainer.urllib.request.urlopen", raise_url_error)
    err_report = generate_decision_explanation(
        result=sim_result,
        use_llm=True,
        api_key="test-fake-gemini-key",
    )
    assert "Deterministic Template Explainer" in err_report.mode
    assert len(err_report.sections) == 7

    # Malformed / empty candidates JSON should also fall back safely
    mock_empty = MagicMock()
    mock_empty.read.return_value = json.dumps({"candidates": []}).encode("utf-8")
    mock_empty.__enter__.return_value = mock_empty
    mock_empty.__exit__.return_value = False
    monkeypatch.setattr("src.ai_explainer.urllib.request.urlopen", lambda req, timeout=12: mock_empty)

    empty_report = generate_decision_explanation(
        result=sim_result,
        use_llm=True,
        api_key="test-fake-gemini-key",
    )
    assert "Deterministic Template Explainer" in empty_report.mode


def test_use_llm_false_never_calls_gemini_even_with_env_key(
    tmp_path: Path, monkeypatch
) -> None:
    """When use_llm=False, no external HTTP request is attempted even if GEMINI_API_KEY is set."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-env-key")
    called = False

    def fail_if_called(req, timeout=12):
        nonlocal called
        called = True
        raise AssertionError("urllib.request.urlopen must not be called when use_llm=False")

    monkeypatch.setattr("src.ai_explainer.urllib.request.urlopen", fail_if_called)
    sim_result = _build_sample_sim_result(tmp_path)

    report = generate_decision_explanation(result=sim_result, use_llm=False)
    assert not called
    assert "Deterministic Template Explainer" in report.mode

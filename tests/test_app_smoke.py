"""Smoke tests for the Streamlit application using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import DEFAULT_DB_PATH
from src.db import fetch_table_counts

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_without_exceptions_and_preserves_database() -> None:
    """App renders all five tabs cleanly without exceptions or mutating SQLite."""
    counts_before = fetch_table_counts(DEFAULT_DB_PATH)
    mtime_before = DEFAULT_DB_PATH.stat().st_mtime

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert len(at.tabs) >= 5
    assert any("MediSentinel AI" in t.value for t in at.title)
    assert len(at.metric) >= 10
    assert fetch_table_counts(DEFAULT_DB_PATH) == counts_before
    assert DEFAULT_DB_PATH.stat().st_mtime == mtime_before


def test_app_expired_batch_demo_preview_toggle_is_in_memory_only() -> None:
    """Toggling the expired-batch preview surfaces BAT-DEMO-EXP without editing SQLite."""
    counts_before = fetch_table_counts(DEFAULT_DB_PATH)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    preview_cb = next(cb for cb in at.checkbox if cb.key == "demo_expired_batch_preview")
    preview_cb.check().run()

    assert not at.exception
    assert any("BAT-DEMO-EXP" in info.value for info in at.info)
    assert fetch_table_counts(DEFAULT_DB_PATH) == counts_before


def test_app_load_and_run_recall_preset_smoke() -> None:
    """Selecting the dynamically resolved recall preset and running it succeeds cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    preset_select = next(sb for sb in at.selectbox if sb.key == "demo_preset_select")
    preset_select.select("4. Medicine Recall").run()

    load_btn = next(btn for btn in at.button if btn.label == "Load & Run Preset")
    load_btn.click().run()

    assert not at.exception
    assert at.session_state["active_demo_preset"] == "4. Medicine Recall"
    scenario = at.session_state["crisis_active_scenario"]
    assert scenario.recalled_medicine_id is not None
    assert scenario.recalled_batch_id is not None

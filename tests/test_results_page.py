"""The results page renders from saved results, and says so when there are none."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

PAGE = "../pages/1_Results_and_method.py"
RESULTS = Path(__file__).resolve().parent.parent / "artifacts" / "main"


@pytest.mark.skipif(not (RESULTS / "runs" / "test").exists(), reason="needs the saved main run")
def test_results_page_shows_every_tab_from_the_saved_run(monkeypatch):
    monkeypatch.setenv("KVC_RESULTS", str(RESULTS))
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "1 · The problem", "2 · How we test", "3 · The methods", "4 · Results", "5 · Why methods fail", "6 · Decisions",
    ]  # fmt: skip
    assert len(app.expander) >= 20  # one per logged decision, plus the full table
    app.radio[1].set_value("Memory while answering (% of full)").run()  # memory choice on the results tab
    assert not app.exception


def test_results_page_explains_when_nothing_has_run(monkeypatch, tmp_path):
    monkeypatch.setenv("KVC_RESULTS", str(tmp_path))
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not app.exception
    assert "No results found" in app.warning[0].value

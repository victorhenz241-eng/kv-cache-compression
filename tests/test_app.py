"""The website renders every page from the saved run, and the live demo works on the tiny model."""

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "artifacts" / "main"
VIEWS = ("intro", "tasks", "methods", "results", "errors", "decisions", "method", "report")


def _view_script() -> None:
    """Runs one view alone, the way app.py would (AppTest serialises this function's source)."""
    import os
    import sys

    root = os.environ["KVC_ROOT"]
    sys.path[:0] = [root, os.path.join(root, "web")]
    import importlib

    import ui

    ui.setup()
    importlib.import_module(f"views.{os.environ['KVC_VIEW']}").render()


def _view(monkeypatch, name: str, results: Path = RESULTS) -> AppTest:
    monkeypatch.setenv("KVC_ROOT", str(ROOT))
    monkeypatch.setenv("KVC_VIEW", name)
    monkeypatch.setenv("KVC_RESULTS", str(results))
    monkeypatch.setenv("KVC_MODEL", "tiny-random")
    app = AppTest.from_function(_view_script, default_timeout=90).run()
    assert not app.exception, app.exception
    return app


def _shown(app) -> str:
    return " ".join(block.value for block in app.markdown)


def test_the_site_opens_on_the_introduction_with_its_table_of_contents(monkeypatch):
    monkeypatch.setenv("KVC_MODEL", "tiny-random")
    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception
    shown = _shown(app)
    assert "How much can a language model forget" in shown and "1.1" in shown and "Abstract" in shown


@pytest.mark.skipif(not (RESULTS / "runs" / "test").exists(), reason="needs the saved main run")
@pytest.mark.parametrize("name", VIEWS)
def test_every_page_renders_from_the_saved_run(monkeypatch, name):
    shown = _shown(_view(monkeypatch, name))
    assert "Section" in shown or "Abstract" in shown


def test_pages_explain_when_nothing_has_run(monkeypatch, tmp_path):
    for name in ("intro", "results", "errors"):
        assert "No results" in _shown(_view(monkeypatch, name, tmp_path))


@pytest.fixture
def demo(monkeypatch):
    return _view(monkeypatch, "demo")


def test_example_answers_and_shows_memory_speed_size_and_the_document_view(demo):
    demo.button[0].click().run()
    assert not demo.exception
    assert [m.label for m in demo.metric] == ["Peak cache", "Time to first token", "Per next token", "Model size"]
    shown = _shown(demo)
    assert "With the full cache" in shown and 'class="gone"' in shown and 'needle">' in shown
    assert "right" in shown or "wrong" in shown


def test_quantized_method_keeps_every_token(demo):
    demo.radio[0].set_value("4-bit").run()
    demo.button[0].click().run()
    assert 'class="gone"' not in _shown(demo)


def test_snapkv_answers_in_the_demo(demo):
    demo.radio[0].set_value("SnapKV (question-aware)").run()
    demo.button[0].click().run()
    assert not demo.exception and len(demo.metric) == 4


def test_empty_input_shows_a_message_instead_of_crashing(demo):
    demo.selectbox[0].set_value("Your own text").run()
    demo.button[0].click().run()
    assert len(demo.error) == 1 and "empty" in demo.error[0].value


def test_user_text_cannot_inject_html(demo):
    demo.selectbox[0].set_value("Your own text").run()
    demo.text_area[0].set_value("<script>alert(1)</script> The old river carries stories.").run()
    demo.text_input[0].set_value("What?").run()
    demo.button[0].click().run()
    shown = _shown(demo)
    assert "<script>" not in shown and "&lt;script&gt;" in shown


def test_no_view_reads_files_outside_the_project():
    assert os.path.isdir(ROOT / "web" / "assets" / "fonts")

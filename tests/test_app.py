"""The demo page runs end to end, headless, on the offline tiny model."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setenv("KVC_MODEL", "tiny-random")
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    return app


def _shown(app) -> str:
    return " ".join(block.value for block in app.markdown)


def test_example_answers_and_shows_memory_speed_size_and_the_document_view(page):
    page.button[0].click().run()
    assert not page.exception
    labels = [m.label for m in page.metric]
    assert labels == [
        "Peak cache",
        "Time to first token",
        "Per next token",
        "Model size",
    ]
    shown = _shown(page)
    assert "With the full cache" in shown and 'class="gone"' in shown and 'needle">' in shown
    assert "right" in shown or "wrong" in shown


def test_quantized_method_keeps_every_token(page):
    page.radio[0].set_value("4-bit").run()
    page.button[0].click().run()
    assert 'class="gone"' not in _shown(page)


def test_empty_input_shows_a_message_instead_of_crashing(page):
    page.selectbox[0].set_value("Your own text").run()
    page.button[0].click().run()
    assert len(page.error) == 1 and "empty" in page.error[0].value


def test_user_text_cannot_inject_html(page):
    page.selectbox[0].set_value("Your own text").run()
    page.text_area[0].set_value("<script>alert(1)</script> The old river carries stories.").run()
    page.text_input[0].set_value("What?").run()
    page.button[0].click().run()
    shown = _shown(page)
    assert "<script>" not in shown and "&lt;script&gt;" in shown

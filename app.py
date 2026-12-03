"""KV Cache Lab: the project website and the live demo.

Run from the repository root:  make demo  (or streamlit run app.py), then open http://localhost:8501.
Pages live in web/views/; the table of contents in web/nav.py; the look in web/ui.py.
Results are read from artifacts/main (or KVC_RESULTS); the demo model is KVC_MODEL.
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "web")]

import nav  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

st.set_page_config(
    page_title="KV Cache Lab · How much can a model forget?",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded",
)
ui.setup()


def _page(p: nav.Page) -> st.Page:
    module = importlib.import_module(f"views.{p.key}")
    kwargs = {"title": f"{p.number}. {p.title}", "icon": p.icon}
    if p.url:
        kwargs["url_path"] = p.url
    else:
        kwargs["default"] = True
    return st.Page(module.render, **kwargs)


pages = {p.key: _page(p) for p in nav.PAGES}
current = st.navigation(list(pages.values()), position="hidden")
current_key = next(k for k, pg in pages.items() if pg.title == current.title)
ui.sidebar(pages, current_key)
current.run()
ui.pager(pages, current_key)
ui.footer()

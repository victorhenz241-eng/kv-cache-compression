"""KV Cache Lab: ask a long document a question with a compressed memory, and see what was kept.

Run with ``streamlit run app.py`` (or ``make demo``) and open http://localhost:8501.
Set ``KVC_MODEL`` to choose the model (default Qwen/Qwen2.5-0.5B-Instruct;
``tiny-random`` gives an offline model with meaningless answers, for tests).
"""

from __future__ import annotations

import html
import os
from dataclasses import dataclass

import streamlit as st

from src.engine import Engine
from src.inference import (
    DEFAULT_MODEL,
    TINY,
    FreeAnswer,
    InputError,
    ask,
    first_number,
    load_model,
    pick_device,
)
from src.methods import MethodSpec
from src.preprocessing import make_task, synthetic_sentences

INK, MUTED, ACCENT, GOOD, BAD = "#191919", "#666666", "#257de0", "#006c10", "#c0392b"
METHODS = {
    "Full cache": "full",
    "Sliding window": "window",
    "Heavy hitters (attention)": "heavy_hitter",
    "SnapKV (question-aware)": "snapkv",
    "8-bit": "q8",
    "4-bit": "q4",
    "4-bit, keys per channel": "q4c",
}
CSS = f"""
<style>
  #MainMenu, footer {{ visibility: hidden; }}
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  h1 {{ font-size: 2rem; letter-spacing: -0.02em; margin-bottom: 0; }}
  .lede {{ color: {MUTED}; font-size: 1.02rem; margin: 0.2rem 0 1.4rem; max-width: 48rem; }}
  .card {{ border: 1px solid #e7e5e4; border-radius: 12px; padding: 0.9rem 1.1rem; height: 100%; }}
  .card .label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: {MUTED}; }}
  .card .answer {{ font-size: 1.25rem; font-weight: 600; color: {INK}; margin-top: 0.25rem; word-break: break-word; }}
  .badge {{ display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 0.1rem 0.5rem; border-radius: 999px; margin-left: 0.4rem; }}
  .badge.good {{ background: #e8f5ea; color: {GOOD}; }}
  .badge.bad {{ background: #fbeaea; color: {BAD}; }}
  .doc {{ border: 1px solid #e7e5e4; border-radius: 12px; padding: 1rem 1.1rem; max-height: 22rem; overflow-y: auto;
         font-size: 0.92rem; line-height: 1.75; color: {INK}; }}
  .doc .gone {{ color: #b8b5b2; text-decoration: line-through; text-decoration-color: #d6d3d1; }}
  .doc .part {{ color: #8a8582; }}
  .doc .needle {{ background: #e3efff; border-radius: 3px; box-shadow: 0 0 0 1px {ACCENT}; }}
  .legend span {{ margin-right: 1.2rem; font-size: 0.85rem; color: {MUTED}; }}
</style>
"""


@dataclass(frozen=True)
class Example:
    """A ready-made document with a known answer."""

    document: str
    question: str
    answer: str | None
    needle: str | None


@st.cache_resource(show_spinner="Loading the model (the first time takes a minute)...")
def get_engine(name: str) -> tuple[Engine, object, str]:
    """Load the model once. Falls back to the offline tiny model if the real one cannot load."""
    try:
        model, tokenizer = load_model(name)
        return Engine(model), tokenizer, ""
    except Exception as error:  # noqa: BLE001 - any loading failure gets the same fallback and message
        model, tokenizer = load_model(TINY)
        return (
            Engine(model),
            tokenizer,
            f"Could not load {name} ({type(error).__name__}); using the tiny offline model, whose answers are meaningless.",
        )


@st.cache_resource(show_spinner=False)  # not cache_data: the page runs as a module, so Example cannot be pickled
def examples(_tokenizer, model_name: str) -> dict[str, Example]:
    """Needle-in-a-haystack examples built with the loaded tokenizer."""
    del model_name  # only used as part of the cache key
    sentences = synthetic_sentences(3000, 99)
    passkey = make_task("passkey", "test", 1000, 0.3, False, 0, sentences, _tokenizer)
    multikey = make_task("multikey", "test", 2000, 0.6, False, 1, sentences, _tokenizer)
    return {
        "Pass key hidden in 1,000 tokens": Example(passkey.document, passkey.question, passkey.answer, passkey.needle),
        "Magic number among look-alikes, 2,000 tokens": Example(
            multikey.document, multikey.question, multikey.answer, multikey.needle
        ),
        "Your own text": Example("", "", None, None),
    }


def method_spec(choice: str, budget: float, n_sink: int) -> MethodSpec:
    """Turn the page's controls into a method description."""
    kind = METHODS[choice]
    if kind == "q8":
        return MethodSpec("quantized", bits=8)
    if kind == "q4":
        return MethodSpec("quantized", bits=4)
    if kind == "q4c":
        return MethodSpec("quantized", bits=4, key_axis="channel")
    if kind == "snapkv":
        return MethodSpec("snapkv", budget=budget)
    return MethodSpec(kind, budget=budget, n_sink=n_sink)


def document_html(result: FreeAnswer, needle: str | None) -> str:
    """The document with each token styled by how much of it the cache kept."""
    text, spans, cursor = "".join(result.document_tokens), [], 0
    needle_start = text.find(needle) if needle else -1
    needle_end = needle_start + len(needle) if needle_start >= 0 else -1
    for piece, share in zip(result.document_tokens, result.kept_share, strict=True):
        css = [] if share >= 0.999 else (["gone"] if share <= 0.001 else ["part"])
        if needle_start <= cursor < needle_end:
            css.append("needle")
        cursor += len(piece)
        spans.append(f'<span class="{" ".join(css)}">{html.escape(piece)}</span>' if css else html.escape(piece))
    return f'<div class="doc">{"".join(spans)}</div>'


def answer_card(title: str, result: FreeAnswer, expected: str | None) -> str:
    """One answer with a right/wrong badge when the answer is known."""
    badge = ""
    if expected:
        right = first_number(result.text) == expected
        badge = f'<span class="badge {"good" if right else "bad"}">{"right" if right else "wrong"}</span>'
    return f'<div class="card"><div class="label">{html.escape(title)}{badge}</div><div class="answer">{html.escape(result.text) or "(no answer)"}</div></div>'


def controls() -> tuple[MethodSpec, bool]:
    """Method, budget and comparison controls."""
    choice = st.radio("Cache method", list(METHODS), index=2, horizontal=True)
    budget, n_sink = 1.0, 4
    if METHODS[choice] in ("window", "heavy_hitter", "snapkv"):
        left, right = st.columns([3, 1])
        budget = left.slider(
            "Memory budget (share of the prompt kept)",
            0.05,
            1.0,
            0.25,
            0.05,
            format="%.2f",
        )
        n_sink = right.number_input("First tokens kept", 0, 64, 4)
    compare = st.toggle("Also answer with the full cache", value=METHODS[choice] != "full")
    return method_spec(choice, budget, int(n_sink)), compare


def show_results(
    results: dict[str, FreeAnswer],
    expected: str | None,
    needle: str | None,
    engine: Engine,
) -> None:
    """Answers, numbers and the document view."""
    main = results["compressed"]
    full = results.get("full")
    columns = st.columns(2 if full else 1)
    columns[0].markdown(answer_card("With the chosen cache", main, expected), unsafe_allow_html=True)
    if full:
        columns[1].markdown(answer_card("With the full cache", full, expected), unsafe_allow_html=True)
    st.write("")
    full_bytes = engine.shape.full_cache_bytes(
        main.prompt_tokens + len(main.generation.token_ids), engine.dtype.itemsize
    )
    a, b, c, d = st.columns(4)
    a.metric(
        "Peak cache",
        f"{main.generation.peak_cache_bytes / 2**20:.1f} MB",
        f"{main.generation.peak_cache_bytes / full_bytes:.0%} of full",
        delta_color="off",
    )
    b.metric("Time to first token", f"{main.generation.ttft_s:.2f} s")
    c.metric("Per next token", f"{1000 * main.generation.seconds_per_token:.0f} ms")
    d.metric("Model size", f"{engine.n_parameters() / 1e6:,.0f} M parameters")
    st.markdown("#### What the cache still remembers at the end")
    st.markdown(
        '<div class="legend"><span>kept in every layer</span><span class="part" style="color:#8a8582">kept in some layers</span>'
        '<span style="color:#b8b5b2;text-decoration:line-through">evicted</span>'
        + (
            '<span style="box-shadow:0 0 0 1px #257de0;background:#e3efff;border-radius:3px;padding:0 3px">the answer</span>'
            if needle
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(document_html(main, needle), unsafe_allow_html=True)


def main() -> None:
    """Lay out the page."""
    st.set_page_config(page_title="KV Cache Lab", page_icon="🧠", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    name = os.environ.get("KVC_MODEL", DEFAULT_MODEL)
    engine, tokenizer, warning = get_engine(name)
    with st.sidebar:
        st.markdown("### Model")
        st.caption(f"**{name if not warning else TINY}** on {pick_device().type.upper()}")
        st.markdown("### How it works")
        st.caption(
            "While a model reads, every layer keeps a key and a value for every token: the KV cache. "
            "It grows with the text. Compressed caches keep less: a recent window, the tokens that got the most "
            "attention, or every token with fewer bits. The page shows the answer and which tokens survived."
        )
        st.caption("Course project, not a product. Answers can be wrong.")
    st.markdown("# KV Cache Lab")
    st.markdown('<div class="lede">How much of its memory can a language model throw away and still answer? '
                "Pick a document, choose how to compress the cache, and see what it kept.</div>", unsafe_allow_html=True)  # fmt: skip
    if warning:
        st.warning(warning)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        options = examples(tokenizer, name)
        example = options[st.selectbox("Document", list(options))]
        uploaded = st.file_uploader("or upload a .txt file", type=["txt"])
        document = example.document
        if uploaded is not None:
            try:
                document = uploaded.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("This file is not plain UTF-8 text. Save it as .txt and try again.")
                return
        document = st.text_area("Text", document, height=180)
        question = st.text_input("Question", example.question)
    with right:
        spec, compare = controls()
        run = st.button("Answer", type="primary", use_container_width=True)

    if run:
        try:
            with st.spinner("Reading the document..."):
                results = {"compressed": ask(engine, tokenizer, document, question, spec)}
                if compare and spec.kind != "full":
                    results["full"] = ask(engine, tokenizer, document, question, MethodSpec("full"))
        except InputError as error:
            st.error(str(error))
            return
        known = example.answer if document == example.document and question == example.question else None
        st.session_state["last"] = (results, known, example.needle if known else None)
    if "last" in st.session_state:
        st.divider()
        show_results(*st.session_state["last"], engine)


main()

"""5. Try it: ask a long document a question with a compressed cache, and see what it kept.

The model is ``KVC_MODEL`` (default Qwen/Qwen2.5-0.5B-Instruct; ``tiny-random`` gives an
offline model with meaningless answers, for tests).
"""

from __future__ import annotations

import html
import os
from dataclasses import dataclass

import streamlit as st
import ui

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

INK, MUTED, ACCENT, GOOD, BAD = ui.INK, ui.MUTED, ui.ACCENT, "#22735A", "#B4441C"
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
  .lede {{ color: {MUTED}; font-size: 1.02rem; margin: 0.2rem 0 1.4rem; max-width: 48rem; }}
  .card {{ border: 1px solid #DAD8D1; border-radius: 4px; background: #fff; padding: 0.9rem 1.1rem; height: 100%; }}
  .card .label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: {MUTED}; }}
  .card .answer {{ font-size: 1.25rem; font-weight: 600; color: {INK}; margin-top: 0.25rem; word-break: break-word; }}
  .badge {{ display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 0.1rem 0.5rem; border-radius: 999px; margin-left: 0.4rem; }}
  .badge.good {{ background: #e8f5ea; color: {GOOD}; }}
  .badge.bad {{ background: #fbeaea; color: {BAD}; }}
  .demo-doc {{ border: 1px solid #DAD8D1; background: #fff; border-radius: 4px; padding: 1rem 1.1rem; max-height: 22rem; overflow-y: auto;
         font-size: 0.92rem; line-height: 1.75; color: {INK}; margin-bottom: 2rem; }}
  .demo-doc .gone {{ color: #b8b5b2; text-decoration: line-through; text-decoration-color: #d6d3d1; }}
  .demo-doc .part {{ color: #8a8582; }}
  .demo-doc .needle {{ background: #E3EEEE; border-radius: 3px; outline: 1.5px solid {ACCENT}; outline-offset: 1px;
         padding: 0 1px; -webkit-box-decoration-break: clone; box-decoration-break: clone; }}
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
        "Magic number among decoys, 2,000 tokens": Example(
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


def needle_share(result: FreeAnswer, needle: str | None) -> float | None:
    """Share of the needle's tokens still in the cache at the end, averaged over layers."""
    text = "".join(result.document_tokens)
    start = text.find(needle) if needle else -1
    if start < 0:
        return None
    shares, cursor = [], 0
    for piece, share in zip(result.document_tokens, result.kept_share, strict=True):
        if start <= cursor < start + len(needle):
            shares.append(share)
        cursor += len(piece)
    return sum(shares) / len(shares) if shares else None


def document_html(result: FreeAnswer, needle: str | None) -> str:
    """The document with each token styled by how much of it the cache kept."""
    text, spans, cursor = "".join(result.document_tokens), [], 0
    needle_start = text.find(needle) if needle else -1
    needle_end = needle_start + len(needle) if needle_start >= 0 else -1
    inside = False
    for piece, share in zip(result.document_tokens, result.kept_share, strict=True):
        css = [] if share >= 0.999 else (["gone"] if share <= 0.001 else ["part"])
        in_needle = needle_start <= cursor < needle_end
        if in_needle and not inside:
            spans.append('<span class="needle">')  # one outline around the whole needle sentence
        elif inside and not in_needle:
            spans.append("</span>")
        inside = in_needle
        cursor += len(piece)
        spans.append(f'<span class="{" ".join(css)}">{html.escape(piece)}</span>' if css else html.escape(piece))
    if inside:
        spans.append("</span>")
    return f'<div class="demo-doc">{"".join(spans)}</div>'


def answer_card(title: str, result: FreeAnswer, expected: str | None) -> str:
    """One answer with a right/wrong badge when the answer is known."""
    badge = ""
    if expected:
        right = first_number(result.text) == expected
        badge = f'<span class="badge {"good" if right else "bad"}">{"right" if right else "wrong"}</span>'
    return f'<div class="card"><div class="label">{html.escape(title)}{badge}</div><div class="answer">{html.escape(result.text) or "(no answer)"}</div></div>'


def controls() -> tuple[MethodSpec, bool]:
    """Method, budget and comparison controls."""
    choice = st.radio("Cache method", list(METHODS), index=2, horizontal=True, key="method")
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
    kept = needle_share(main, needle)
    if expected and kept is not None and first_number(main.text) != expected:
        if kept < 0.5:
            why = f"Only {kept:.0%} of the needle sentence is still in the cache: the answer was evicted before the question."
        else:
            why = (
                f"{kept:.0%} of the needle sentence is still in the cache, yet the model did not read the number back."
            )
        hint = " Try SnapKV with the same budget: it chooses what to keep after reading the question."
        ui.callout(
            why + (hint if METHODS.get(st.session_state.get("method", ""), "") in ("window", "heavy_hitter") else "")
        )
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
        delta_arrow="off",
    )
    b.metric("Time to first token", f"{main.generation.ttft_s:.2f} s")
    c.metric("Per next token", f"{1000 * main.generation.seconds_per_token:.0f} ms")
    d.metric("Model size", f"{engine.n_parameters() / 1e6:,.0f} M parameters")
    st.caption(
        "The first answer after the site starts also loads the model, so its time to first token is higher. "
        "Peak cache: the window and heavy hitters also hold the 256-token chunk being read, so on a short "
        "document they sit above the budget; SnapKV holds the whole prompt once before it evicts."
    )
    st.markdown("### What the cache still remembers at the end")
    st.markdown(
        '<div class="legend"><span>kept in every layer</span><span class="part" style="color:#8a8582">kept in some layers</span>'
        '<span style="color:#b8b5b2;text-decoration:line-through">evicted</span>'
        + (
            '<span style="box-shadow:0 0 0 1px #0B5F66;background:#E3EEEE;border-radius:3px;padding:0 3px">the answer</span>'
            if needle
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(document_html(main, needle), unsafe_allow_html=True)


def render() -> None:
    """Lay out the page."""
    ui.header(
        "Section 5 · Try it",
        "Ask a long document a question",
        "Pick a document, choose how to compress the cache, and see the answer and what the cache "
        "still remembers. The model runs on this machine; answers can be wrong.",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    ui.section("demo", "s5-1")
    name = os.environ.get("KVC_MODEL", DEFAULT_MODEL)
    engine, tokenizer, warning = get_engine(name)
    ui.html(f'<p class="caption"><b>Model.</b> {name if not warning else TINY} on {pick_device().type.upper()}</p>')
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

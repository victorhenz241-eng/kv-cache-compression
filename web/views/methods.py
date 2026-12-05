"""3. Methods: what the cache stores, and the four ways we shrink it."""

import store
import streamlit as st
import ui

PAGE = "methods"


def _method(name: str, family: str, rule: str, body: str, source: str) -> None:
    colour = ui.FAMILY_COLOUR[family]
    ui.html(
        f'<div class="hyp" style="border-left:4px solid {colour}"><h4>{name}</h4>'
        f'<p class="rule">{rule}</p><p>{body}</p><p class="caption" style="margin:.3rem 0 0">{source}</p></div>'
    )


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 3 · Methods",
        "Forget some words, or remember all of them less precisely",
        "Every method is a small class with one job: decide what the cache keeps after each step. "
        "The model, the tasks and the memory counter are the same for all of them.",
    )

    ui.section(PAGE, "s3-1")
    st.markdown(
        "For each token and each of the 24 layers, the model stores a **key** (what this token is "
        "about, used to decide where to look) and a **value** (what to read once it looks there). "
        "A new token compares its *query* with every stored key; the scores, after a softmax, are the "
        "**attention weights**, and the answer is the weighted mix of the values."
    )
    st.latex(r"\text{attention}(q) = \operatorname{softmax}\!\Big(\frac{q K^\top}{\sqrt{d}}\Big) V")
    ui.box(
        "decision",
        "<p>Keys are stored <b>after</b> the rotary position encoding is applied. A kept token therefore "
        "keeps its true position when others around it are evicted, and no method needs to recompute "
        "anything. The prompt is read in chunks of 256 tokens. The streaming eviction methods (sliding window, "
        "heavy hitters) evict between chunks, so they never hold the whole document at once; SnapKV and the "
        "quantized caches do hold it, at full or reduced precision.</p>",
    )
    st.markdown(
        "Two families of compression follow from this picture: **keep fewer tokens** (eviction) or **keep every token with fewer bits** (quantization)."
    )

    ui.section(PAGE, "s3-2")
    _method(
        "Sliding window with attention sinks",
        "Sliding window",
        "Keep the first few tokens and the most recent ones; forget the middle.",
        "The simplest eviction rule. The first tokens are kept because models send a large share of "
        "their attention to them whatever they say (<i>attention sinks</i>); removing them breaks the "
        "softmax. Tuned: 4 sink tokens.",
        "StreamingLLM, Xiao et al., ICLR 2024",
    )
    ui.section(PAGE, "s3-3")
    _method(
        "Heavy hitters (H2O)",
        "Heavy hitters",
        "Keep the sinks, a recent window, and the tokens that received the most attention so far.",
        "Words the model kept looking at must matter. Attention received is summed over every step and "
        "every head of a layer; one decision per layer keeps tensors rectangular. Tuned: half of the "
        "budget for recent tokens.",
        "H2O, Zhang et al., NeurIPS 2023",
    )
    ui.box(
        "limit",
        "<p>Heavy hitters choose <b>while reading</b>, before the question is known. A token that only "
        "matters for the question (the needle) has received little attention when it is evicted.</p>",
        label="The flaw run 2 revealed",
    )
    ui.section(PAGE, "s3-4")
    _method(
        "SnapKV (question-aware)",
        "SnapKV",
        "Read everything, then keep the tokens the question looks at most, and the question itself.",
        "The last 32 prompt tokens (the question and the chat template around it) act as an observation "
        "window. Each earlier token is scored by the attention they pay to it, smoothed over 7 "
        "neighbours so a multi-token number is kept whole; the best fill the budget. Eviction happens "
        "once, after reading; generated tokens are all kept.",
        "SnapKV, Li et al., 2024 · added in run 3",
    )
    ui.box(
        "note",
        "<p>The price: the whole prompt sits in memory once while it is read. SnapKV saves memory "
        "<b>while answering</b>, not while reading, so Results reports both numbers.</p>",
        label="Trade-off",
    )
    ui.section(PAGE, "s3-5")
    _method(
        "Quantization to 8 or 4 bits",
        "Quantized",
        "Keep every token, but round each number to one of 256 (8-bit) or 16 (4-bit) levels.",
        "Numbers are split into groups of 32; each group stores its minimum and step size, and each "
        "number a small integer. Two 4-bit codes share one byte, so memory is real. The 32 newest "
        "tokens stay exact. In run 3, keys can share a scale <b>per channel</b> across 32 tokens instead "
        "of per token, because a few key channels hold very large values that ruin a per-token scale.",
        "KIVI, Liu et al., ICML 2024",
    )
    st.latex(
        r"\hat x = m + s \cdot \operatorname{round}\!\Big(\frac{x - m}{s}\Big), \quad s = \frac{\max - \min}{2^{b} - 1}"
    )

    ui.section(PAGE, "s3-6")
    st.markdown("A made-up document of 60 tokens. Choose a method and see what it keeps.")
    c1, c2, c3 = st.columns(3)
    kind = c1.selectbox(
        "Method", ["window", "heavy_hitter", "snapkv", "quantized"], format_func=lambda k: store.FAMILY[k]
    )
    if kind == "quantized":
        budget = 1.0
        c2.caption("**Memory budget**: not used. Every token is kept; memory falls through fewer bits.")
    else:
        budget = c2.slider("Memory budget", 0.1, 0.6, 0.25, 0.05)
    needle = c3.slider("Position of the needle", 3, 52, 25)
    ui.html(_key(kind) + _strip(kind, 60, budget, needle))
    ui.caption(
        "Figure 3.1",
        "One box per token. The attention pattern is a cartoon of what we measured, not the real model.",
    )
    notes = {
        "window": "Only a needle near the end survives.",
        "heavy_hitter": "Early tokens collect attention from every later token, so they look important; a needle in the middle is dropped.",
        "snapkv": "The question points at the needle, so it is kept wherever it is.",
        "quantized": "Nothing is dropped; everything except the newest tokens is blurred.",
    }
    ui.callout(notes[kind])


def _key(kind: str) -> str:
    """The legend of the token strip, listing only what this method can show."""
    items = [("background:" + ui.ACCENT, "kept")]
    if kind == "quantized":
        items = [("background:" + ui.ACCENT, "kept exactly"), ("background:#8FC0C4", "kept but rounded")]
    else:
        items += [("box-shadow:inset 0 0 0 1px #C9C6BD", "evicted"), ("background:" + ui.INK, "the question")]
    items.append(("outline:2px solid #C2410C;outline-offset:1px;background:transparent", "the needle"))
    return (
        '<div class="strip-key">'
        + "".join(f'<span><i style="{css}"></i>{label}</span>' for css, label in items)
        + "</div>"
    )


def _strip(kind: str, n: int, budget: float, needle: int) -> str:
    keep = max(4, round(budget * n))
    question = set(range(n - 4, n))
    if kind == "window":
        kept = set(range(2)) | set(range(n - (keep - 2), n))
    elif kind == "heavy_hitter":
        recent = keep // 2
        scores = {i: (n - i) + (3 if i % 7 == 0 else 0) for i in range(2, n - recent)}
        top = sorted(scores, key=scores.get, reverse=True)[: keep - 2 - recent]
        kept = set(range(2)) | set(top) | set(range(n - recent, n))
    elif kind == "snapkv":
        others = [i for i in range(n - 4) if i % 9 == 4][: max(0, keep - 7)]
        kept = question | {needle - 1, needle, needle + 1} | set(others)
    else:
        kept = set(range(n))
    cells = []
    for i in range(n):
        cls = "tok"
        if i in kept:
            cls += " blur" if kind == "quantized" and i < n - 4 else " kept"
        if i in question and i in kept and kind != "quantized":
            cls += " q"
        if i == needle:
            cls += " needle"
        cells.append(f'<div class="{cls}" title="token {i}"></div>')
    return f'<div class="strip">{"".join(cells)}</div>'

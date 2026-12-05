"""1. Introduction: the problem, why it matters, my approach and the answer in one figure."""

import altair as alt
import pandas as pd
import store
import streamlit as st
import ui

PAGE = "intro"


def render() -> None:
    """Draw this page."""
    ui.header(
        "Research project · Natural Language Processing",
        store.TITLE,
        "Compressing the memory of a language model while it reads, and measuring what each method "
        "costs in correct answers<br>" + " · ".join(store.TEAM),
    )
    if not store.available():
        ui.callout(
            f"No results found in <code>{store.results_dir()}</code>. Run <code>make experiments</code> first.",
            warn=True,
        )
        return
    t = store.summary()
    full, int8 = store.find(kind="full"), store.find(kind="quantized", bits=8)
    window = store.find(kind="window", budget=0.25)
    hh = store.find(kind="heavy_hitter", budget=0.25)
    snap = store.find(kind="snapkv", budget=0.25)
    channel = store.find(kind="quantized", bits=4, key_axis="channel")
    channel_text = (
        f" Even 4-bit keeps {store.pct(store.value(channel, 'accuracy'))} once keys share a scale per channel "
        f"({store.pct(store.value(channel, 'peak'), 0)} of the memory)."
        if channel
        else ""
    )
    snap_text = (
        f" Deciding <i>after</i> reading the question (SnapKV) brings eviction to {store.pct(store.value(snap, 'accuracy'))}."
        if snap
        else ""
    )
    ui.html(
        '<div class="abstract">'
        '<p><b class="label">Abstract.</b> While a language model reads, it keeps two lists of numbers '
        "for every word in every layer, the <i>KV cache</i>, so that later words can look back. "
        "This memory grows with the text and soon outweighs the model itself. I rewrote the forward "
        "pass of Qwen2.5-0.5B by hand, checked it against the reference implementation (identical "
        "outputs), and compared five ways to shrink the cache (sliding window, heavy hitters, SnapKV, 8-bit and "
        "4-bit quantization) against the full cache on 120 needle-in-a-haystack questions, "
        "real Wikipedia text and perplexity, with paired significance tests. "
        f"<b>Rounding beats forgetting.</b> 8-bit keys and values keep {store.pct(store.value(int8, 'accuracy'))} "
        f"of answers right (full cache: {store.pct(store.value(full, 'accuracy'))}) with "
        f"{store.pct(store.value(int8, 'peak'), 0)} of the memory, while keeping a quarter of the words, "
        f"by recency or by attention, answers only {_range(store.value(window, 'accuracy'), store.value(hh, 'accuracy'))}"
        ": the needle is gone before the question arrives."
        f"{snap_text}{channel_text} vLLM, the production engine, gives the same answers as my engine, far faster.</p></div>"
    )
    ui.stats(
        [
            (f"{int(t.loc[full, 'n'])}", "test questions per method, never used for tuning"),
            (str(len(t)), "methods and variants compared, same questions"),
            ("0.0", "largest logit gap between my engine and Hugging Face"),
            (f"{len(store.decisions())}", "decisions logged with their reason"),
        ]
    )

    ui.section(PAGE, "s1-1")
    st.markdown(
        "A transformer reads text one token (about ¾ of a word) at a time. To let a new token look back "
        "at the earlier ones, every layer stores a **key** and a **value** for each token it has seen. "
        "That store is the **KV cache**. It makes generation fast (nothing is recomputed) but its size "
        "grows in a straight line with the length of the text and with the number of people served."
    )
    ui.html(
        '<div class="question">How much of its KV cache can a language model forget, or blur, '
        "and still answer a question about a long document?</div>"
    )
    st.markdown(
        "I do not train anything. I ask an engineering question the data can answer: **for a given "
        "memory budget, which way of compressing the cache keeps the most correct answers?**"
    )

    ui.section(PAGE, "s1-2")
    st.markdown("Move the sliders: the cache soon outweighs the model.")
    left, right = st.columns([2, 3])
    with left:
        tokens = st.select_slider(
            "Length of the text (tokens)", options=[1_000, 4_000, 16_000, 32_000, 128_000], value=32_000
        )
        users = st.slider("People served at the same time", 1, 64, 8)
        bits = st.radio("Precision of each number", [16, 8, 4], format_func=lambda b: f"{b}-bit", horizontal=True)
    rows = []
    for model, shape, weights in (
        ("Qwen2.5-0.5B (this project)", store.QWEN, 1.0),
        ("Llama-3.1-8B", store.LLAMA_8B, 16.0),
    ):
        cache = shape.full_cache_bytes(tokens, 4) * bits / 32 / 1e9 * users
        rows += [
            {"model": model, "part": "KV cache", "GB": cache},
            {"model": model, "part": "Weights", "GB": weights},
        ]
    frame = pd.DataFrame(rows)
    frame["limit"] = 15.0
    base = alt.Chart(frame)
    bars = base.mark_bar(height=18, cornerRadiusEnd=2).encode(
        y=alt.Y("part:N", title=None, axis=alt.Axis(labelColor=ui.INK, labelFontSize=12)),
        x=alt.X("GB:Q", title="Memory (GB)"),
        color=alt.Color(
            "part:N",
            scale=alt.Scale(domain=["KV cache", "Weights"], range=[ui.ACCENT, "#B5B9BF"]),
            legend=None,
        ),
        tooltip=["model", "part", alt.Tooltip("GB:Q", format=".2f")],
    )
    gpu = base.mark_rule(strokeDash=[4, 3], color="#C2410C", strokeWidth=1.5).encode(
        x=alt.X("limit:Q", title="Memory (GB)")
    )
    chart = (
        alt.layer(bars, gpu)
        .properties(height=60, width=270)
        .facet(
            row=alt.Row("model:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight=600))
        )
    )
    with right:
        st.altair_chart(chart, width="content")
    ui.caption(
        "Figure 1.1",
        "Cache size = 2 (key and value) × layers × key-value heads × head size × tokens × bytes per number, "
        "times the number of people served. The dashed line is the 15 GB of a free Colab GPU.",
    )
    ui.box(
        "definition",
        "<p><b>KV cache compression</b>: storing fewer tokens (<i>eviction</i>) or storing each number with "
        "fewer bits (<i>quantization</i>), so that longer texts or more users fit on the same GPU.</p>",
    )

    ui.section(PAGE, "s1-3")
    st.markdown("My approach rests on three ideas:")
    st.markdown(
        "1. **Own the cache.** I wrote the model's forward pass myself (Hugging Face only gives the "
        "weights), so every method decides exactly what is stored, and memory is counted in real bytes.\n"
        "2. **Hide a needle I can find.** Each question hides a number at a known place in a long text, "
        "so every wrong answer can be traced: was the number evicted, blurred, or misread?\n"
        "3. **Tune on one set, test once on another.** Settings are chosen on 60 validation questions; "
        "the 120 test questions are used once, and every method is compared on the same ones."
    )
    steps = [
        ("Build", "Hand-written Qwen2 forward pass and five cache classes"),
        ("Check", "Identical logits and tokens to Hugging Face on the real weights"),
        ("Test", "Needle tasks, real text, perplexity; tuned on validation only"),
        ("Compare", "Paired McNemar tests, bootstrap intervals, error categories"),
        ("Reference", "vLLM on the same GPU and questions"),
    ]
    ui.html(
        '<div class="pipeline">'
        + "".join(
            f'<div><div class="t">{i}. {t}</div><div class="d">{d}</div></div>' for i, (t, d) in enumerate(steps, 1)
        )
        + "</div>"
    )

    ui.section(PAGE, "s1-4")
    st.markdown(
        "Each dot is one method on the same 120 questions: memory used while answering (left is smaller) "
        "against correct answers (up is better). The best methods sit top left."
    )
    st.altair_chart(_overview(t), width="stretch")
    ui.caption(
        "Figure 1.2",
        "Memory while answering, as a share of the full fp32 cache, against accuracy with its 95% bootstrap "
        "interval. A hollow dot joined by a dashed line is the peak while reading: SnapKV reads the whole "
        "prompt before it evicts. Ablations and the no-cache speed baseline are left out; see Results.",
    )
    best = t[~t.ablation & ~t.kind.isin(["full", "no_cache"])].sort_values("accuracy", ascending=False)
    ui.box(
        "result",
        "<ul>"
        f"<li>Best compressed method: <b>{best.iloc[0]['name']}, {best.iloc[0]['accuracy']:.1f}%</b> "
        f"correct with {best.iloc[0]['peak']:.0f}% of the memory.</li>"
        f"<li>Keeping a quarter of the words: <b>{store.pct(store.value(window, 'accuracy'), 0)}</b> (window) "
        f"and <b>{store.pct(store.value(hh, 'accuracy'), 0)}</b> (heavy hitters, H2O).</li>"
        f"<li>4-bit numbers: <b>{store.pct(store.value(store.find(kind='quantized', bits=4), 'accuracy'), 0)}</b> with "
        "one scale per token (the model often stops answering), "
        f"<b>{store.pct(store.value(store.find(kind='quantized', bits=4, key_axis='channel'), 'accuracy'), 0)}</b> with "
        "keys scaled per channel.</li>"
        "</ul>",
    )

    ui.section(PAGE, "s1-5")
    st.markdown(
        "- **A transparent engine.** About 150 lines replace the library's attention, checked to give "
        "identical outputs, so the cache is mine to change.\n"
        "- **Five compression methods and two baselines, one harness.** Sliding window with attention sinks, "
        "heavy hitters (H2O), SnapKV, 8-bit and 4-bit quantization, against the full cache and no cache, share "
        "the same tasks, budget and memory counter.\n"
        "- **Every error explained.** Five automatic error categories, checked by hand on a sample.\n"
        "- **Results that led to fixes.** Run 2 showed why two methods failed; run 3 tests the published "
        "fixes (SnapKV, per-channel keys) on the same questions.\n"
        "- **A production reference.** vLLM on the same GPU, task by task."
    )


def _range(a: float | None, b: float | None) -> str:
    """Write "about 20%" when two rounded percentages agree, "18% to 22%" when they do not."""
    if a is None or b is None:
        return store.pct(a if b is None else b, 0)
    low, high = sorted((round(a), round(b)))
    return f"about {low}%" if low == high else f"{low}% to {high}%"


def _overview(t: pd.DataFrame) -> alt.Chart:
    """Accuracy against memory while answering; a hollow dot marks a higher peak while reading."""
    frame = t[~t.ablation & (t.kind != "no_cache")].reset_index()
    frame["tag"] = ui.merge_labels(frame, "answering", "accuracy")
    reading = frame[frame.peak - frame.answering > 1]
    frame["where"] = ui.place_labels(
        frame, "answering", "accuracy", lines=list(zip(reading.answering, reading.peak, reading.accuracy, strict=True))
    )
    families = list(dict.fromkeys(frame.family))
    scale = ui.family_scale(families)
    x = alt.X(
        "answering:Q",
        title="Memory while answering (% of the full cache), smaller is better",
        scale=alt.Scale(domain=[0, 105], nice=False),
    )
    y = alt.Y("accuracy:Q", title="Correct answers (%)", scale=alt.Scale(domain=[0, 100]))
    base = alt.Chart(frame).encode(x=x, y=y)
    legend = alt.Legend(title=None, orient="top", direction="horizontal", symbolOpacity=1, symbolType="circle")
    intervals = base.mark_rule(strokeWidth=2, opacity=0.35).encode(
        y="low:Q", y2="high:Q", color=alt.Color("family:N", scale=scale, legend=legend)
    )
    peaks = alt.Chart(reading).encode(y=y, color=alt.Color("family:N", scale=scale, legend=legend))
    links = peaks.mark_rule(strokeDash=[3, 3], strokeWidth=1.2, opacity=0.6).encode(x=x, x2="peak:Q")
    hollow = peaks.mark_point(size=90, filled=False, strokeWidth=1.5, opacity=0.8).encode(
        x=alt.X("peak:Q", scale=alt.Scale(domain=[0, 105], nice=False)),
        tooltip=["name", alt.Tooltip("peak:Q", format=".0f", title="peak while reading (%)")],
    )
    dots = base.mark_circle(size=140, opacity=1).encode(
        color=alt.Color("family:N", scale=scale, legend=legend),
        tooltip=[
            "name",
            alt.Tooltip("accuracy:Q", format=".1f", title="correct (%)"),
            alt.Tooltip("answering:Q", format=".0f", title="memory while answering (%)"),
            alt.Tooltip("peak:Q", format=".0f", title="peak memory (%)"),
        ],
    )
    return alt.layer(intervals, links, hollow, dots, *ui.point_labels(base)).properties(height=380)

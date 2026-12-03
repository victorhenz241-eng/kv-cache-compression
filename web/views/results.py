"""4. Results: accuracy against memory, what explains it, and how robust it is."""

import altair as alt
import pandas as pd
import store
import streamlit as st
import ui

from src.reporting import ablation_pairs

PAGE = "results"


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 4 · Results",
        "Rounding keeps the answers; forgetting loses them",
        "Observations first, interpretation last. Every method answers the same 120 test questions; "
        "p-values come from paired McNemar tests against the full cache.",
    )
    if not store.available():
        ui.callout("No results yet. Run <code>make experiments</code>.", warn=True)
        return
    t = store.summary()

    ui.section(PAGE, "s4-1")
    c1, c2 = st.columns([3, 2])
    memory = c1.radio(
        "Memory measured",
        ["peak", "answering"],
        format_func={"peak": "Peak (most at any moment)", "answering": "While answering (after reading)"}.get,
        horizontal=True,
    )
    ablations = c2.toggle(
        "Show ablations", value=False, help="Variants that switch one idea off: no sinks, no exact recent tokens."
    )
    frame = t[(ablations | ~t.ablation) & (t.kind != "no_cache")].reset_index()
    frame["tag"] = ui.merge_labels(frame, memory, "accuracy")
    families = list(dict.fromkeys(frame.family))
    base = alt.Chart(frame).encode(
        x=alt.X(
            f"{memory}:Q", title="Memory (% of the full cache), smaller is better", scale=alt.Scale(domain=[0, 105])
        ),
        y=alt.Y("accuracy:Q", title="Correct answers (%)", scale=alt.Scale(domain=[0, 100])),
    )
    scale = ui.family_scale(families)
    chart = alt.layer(
        base.mark_rule(strokeWidth=2, opacity=0.35).encode(
            y="low:Q", y2="high:Q", color=alt.Color("family:N", scale=scale, legend=None)
        ),
        base.mark_circle(size=140, opacity=1).encode(
            color=alt.Color("family:N", scale=scale, legend=alt.Legend(title=None)),
            tooltip=[
                alt.Tooltip("name:N", title="method"),
                alt.Tooltip("accuracy:Q", format=".1f", title="correct (%)"),
                alt.Tooltip("low:Q", format=".1f", title="95% CI low"),
                alt.Tooltip("high:Q", format=".1f", title="95% CI high"),
                alt.Tooltip(f"{memory}:Q", format=".0f", title="memory (%)"),
                alt.Tooltip("p:Q", format=".2g", title="p vs full"),
            ],
        ),
        base.mark_text(align="left", dx=9, fontSize=11, color=ui.MUTED).encode(text="tag:N"),
    ).properties(height=400)
    st.altair_chart(chart, width="stretch")
    ui.caption(
        "Figure 4.1",
        "Each dot is one method; the faint line is its 95% bootstrap interval. Peak memory for streaming "
        "eviction includes the 256-token chunk being read on top of the budget, so a 25% budget peaks near 39%.",
    )
    table = frame.set_index("name")[["accuracy", "peak", "answering", "ms"]].rename(
        columns={
            "accuracy": "Correct (%)",
            "peak": "Peak memory (%)",
            "answering": "Memory answering (%)",
            "ms": "ms per token",
        }
    )
    ui.score_table(
        table.sort_values("Correct (%)", ascending=False),
        list(table.columns),
        tie_margin=0.0,
        higher_is_better=("Correct (%)",),
        formats={"ms per token": ".0f", "Peak memory (%)": ".0f", "Memory answering (%)": ".0f"},
    )
    ui.caption("Table 4.1", "<b>Highlighted</b>: best of the column. Memory is a share of the full fp32 cache.")

    ui.section(PAGE, "s4-2")
    for number, (title, text) in enumerate(_findings(t), 1):
        ui.finding(number, title, text)

    ui.section(PAGE, "s4-3")
    st.markdown(
        "Accuracy by where the needle was hidden. Eviction methods only answer when the needle is in the part they keep."
    )
    defaults = [
        store.find(kind=k, **extra)
        for k, extra in (
            ("full", {}),
            ("window", {"budget": 0.25}),
            ("heavy_hitter", {"budget": 0.25}),
            ("snapkv", {"budget": 0.25}),
            ("quantized", {"bits": 8}),
            ("quantized", {"bits": 4}),
        )
    ]
    picks = st.multiselect(
        "Methods", list(t.index), default=[d for d in defaults if d], format_func=lambda label: t.loc[label, "name"]
    )
    rows = [
        {"name": t.loc[m, "name"], "family": t.loc[m, "family"], "depth": float(d), "accuracy": 100 * a}
        for m in picks
        for d, a in store.by(m, "depth").items()
    ]
    if rows:
        frame = pd.DataFrame(rows)
        names = list(dict.fromkeys(frame.name))
        family = dict(zip(frame.name, frame.family, strict=False))
        # colour = family; a second method of the same family is dashed
        dashed = {
            n: "dashed" if [family[m] for m in names[: names.index(n)]].count(family[n]) else "solid" for n in names
        }
        frame["line"] = frame.name.map(dashed)
        lines = (
            alt.Chart(frame)
            .mark_line(point=alt.OverlayMarkDef(size=55, filled=True), strokeWidth=2.2)
            .encode(
                x=alt.X(
                    "depth:Q",
                    title="Position of the needle (0 = start of the text, 1 = end)",
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y=alt.Y("accuracy:Q", title="Correct answers (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "name:N",
                    scale=alt.Scale(domain=names, range=[ui.FAMILY_COLOUR[family[n]] for n in names]),
                    legend=alt.Legend(title=None, columns=3),
                ),
                strokeDash=alt.StrokeDash(
                    "line:N", scale=alt.Scale(domain=["solid", "dashed"], range=[[1, 0], [6, 4]]), legend=None
                ),
                tooltip=["name", "depth", alt.Tooltip("accuracy:Q", format=".0f")],
            )
            .properties(height=320)
        )
        st.altair_chart(lines, width="stretch")
        ui.caption(
            "Figure 4.2",
            "Each point averages 24 questions. Colour is the method family; a second method of the same family is dashed.",
        )

    ui.section(PAGE, "s4-4")
    st.markdown("Each ablation switches one idea off and compares, question by question, with the method that has it.")
    pairs = ablation_pairs(store.run()["test"])
    if pairs:
        rows = [
            (
                f"<b>{name}</b>",
                t.loc[a, "name"],
                t.loc[b, "name"],
                f"{t.loc[a, 'accuracy']:.1f}%",
                f"{t.loc[b, 'accuracy']:.1f}%",
                store.p_text(store.p_between(a, b)),
            )
            for name, a, b in pairs
        ]
        ui.text_table(pd.DataFrame(rows, columns=["Ablation", "A", "B", "Correct A", "Correct B", "McNemar"]))
        ui.caption(
            "Table 4.2", "Exact two-sided McNemar test on the questions where exactly one of the two methods is right."
        )

    ui.section(PAGE, "s4-5")
    real = store.summary("real_text")
    if not real.empty:
        st.markdown("The same tasks with Wikipedia sentences as the haystack (20 questions per method):")
        ui.score_table(
            real.set_index("name")[["accuracy", "peak"]].rename(
                columns={"accuracy": "Correct (%)", "peak": "Peak memory (%)"}
            ),
            ["Correct (%)", "Peak memory (%)"],
            tie_margin=0.0,
            higher_is_better=("Correct (%)",),
            formats={"Peak memory (%)": ".0f"},
        )
        ui.caption(
            "Table 4.3",
            "Real text behaves like synthetic text: the full cache answers everything, compressed methods 20 to 25%.",
        )
    ppl = pd.DataFrame(store.run()["perplexity"])
    if not ppl.empty:
        ppl = ppl.groupby("method", sort=False)["perplexity"].mean().reset_index()
        ppl["name"] = [
            store.short_name(store.run()["test"][m][0]["spec"]) if m in store.run()["test"] else m for m in ppl.method
        ]
        bars = (
            alt.Chart(ppl)
            .mark_bar(height=16, cornerRadiusEnd=2, color=ui.ACCENT)
            .encode(
                x=alt.X("perplexity:Q", title="Perplexity on Wikipedia text, lower is better"),
                y=alt.Y("name:N", sort="x", title=None, axis=alt.Axis(labelColor=ui.INK, labelFontSize=12)),
                tooltip=["name", alt.Tooltip("perplexity:Q", format=".2f")],
            )
        )
        text = bars.mark_text(align="left", dx=4, fontSize=11, color=ui.MUTED).encode(
            text=alt.Text("perplexity:Q", format=".1f")
        )
        st.altair_chart((bars + text).properties(height=alt.Step(26)), width="stretch")
        ui.caption(
            "Figure 4.3",
            "Mean over 8 passages of 2,048 tokens read in chunks of 64. Eviction costs little here: most next words depend on recent text.",
        )

    ui.section(PAGE, "s4-6")
    if store.run()["vllm"]:
        v = store.run()["vllm"][0]
        full = store.find(kind="full")
        ui.stats(
            [
                (f"{100 * v['accuracy']:.1f}%", f"correct with vLLM (ours: {t.loc[full, 'accuracy']:.1f}%)"),
                (
                    f"{1000 * v['ttft_s_median']:.0f} ms",
                    f"to the first token (ours: {1000 * t.loc[full, 'ttft']:.0f} ms)",
                ),
                (f"{v['ms_per_token_median']:.1f} ms", f"per next token (ours: {t.loc[full, 'ms']:.0f} ms)"),
                (f"{v.get('kv_cache_tokens_available', 0):,}", "tokens of cache vLLM reserves on the 15 GB GPU"),
            ]
        )
        agree = sum(v["per_task"].get(r["task_id"]) == r["correct"] for r in store.run()["test"]["full"])
        ui.box(
            "result",
            f"<p>vLLM 0.34 and our engine give the same verdict on <b>{agree} of 120</b> questions. vLLM is much "
            "faster because it fuses attention into GPU kernels, stores the cache in pages "
            "(PagedAttention) and works in 16-bit; our engine trades speed for being readable and changeable.</p>",
        )

    ui.section(PAGE, "s4-7")
    speed = t[~t.ablation].reset_index()
    bars = (
        alt.Chart(speed)
        .mark_bar(height=14, cornerRadiusEnd=2)
        .encode(
            x=alt.X(
                "ms:Q",
                title="Milliseconds per generated token (our engine, T4), lower is faster",
                scale=alt.Scale(type="log"),
            ),
            y=alt.Y("name:N", sort="x", title=None, axis=alt.Axis(labelColor=ui.INK, labelFontSize=12)),
            color=alt.Color("family:N", scale=ui.family_scale(list(dict.fromkeys(speed.family))), legend=None),
            tooltip=["name", alt.Tooltip("ms:Q", format=".0f")],
        )
    )
    st.altair_chart(bars.properties(height=alt.Step(24)), width="stretch")
    ui.caption(
        "Figure 4.4",
        "Log scale. Without a cache every token re-reads the whole text. Our quantized caches are slower, "
        "not faster: they rebuild the numbers at every step, which fused GPU code would avoid.",
    )

    ui.section(PAGE, "s4-8")
    st.markdown(
        "- **The needle must survive until the question.** Streaming eviction, whatever its rule, decides "
        "before the question exists. A fact that matters only to the question looks unimportant until then.\n"
        "- **Attention is a poor guide while reading.** Early tokens collect attention from every later "
        "token, so accumulated attention favours the start, not the needle.\n"
        "- **How you round matters more than how much.** 8 bits, and 4 bits with keys scaled per channel, are "
        "indistinguishable from the full cache; 4 bits with one scale per token break the model entirely.\n"
        "- **Perplexity hides the problem.** Evicting three quarters of the text barely moves perplexity "
        "but destroys retrieval: an average over next words is not a test of memory."
    )
    ui.box(
        "limit",
        "<p>One model, synthetic retrieval tasks, 120 questions per method. Differences of a few points "
        "between methods are within the intervals; read the large gaps, not the small ones.</p>",
    )


def _findings(t: pd.DataFrame) -> list[tuple[str, str]]:
    full = store.find(kind="full")
    int8, int4 = store.find(kind="quantized", bits=8), store.find(kind="quantized", bits=4)
    w25, w25s0 = store.find(kind="window", budget=0.25), store.find(kind="window", budget=0.25, n_sink=0)
    w50, hh50 = store.find(kind="window", budget=0.5), store.find(kind="heavy_hitter", budget=0.5)
    hh25, snap25 = store.find(kind="heavy_hitter", budget=0.25), store.find(kind="snapkv", budget=0.25)
    channel = store.find(kind="quantized", bits=4, key_axis="channel")
    a = lambda label: t.loc[label, "accuracy"]  # noqa: E731
    out = []
    if int8 and full:
        out.append(
            (
                "8-bit keys and values cost nothing measurable.",
                f"{a(int8):.1f}% correct against {a(full):.1f}% for the full cache ({store.p_text(store.p_between(int8, full))}), "
                f"with {t.loc[int8, 'peak']:.0f}% of the memory.",
            )
        )
    if w25:
        depth = store.by(w25, "depth")
        out.append(
            (
                "Eviction keeps only what is recent.",
                f"The 25% window answers {100 * depth.get(0.9, 0):.0f}% of questions when the needle is near the end and "
                f"{100 * max(depth.get(d, 0) for d in (0.1, 0.3, 0.5)):.0f}% when it is in the first half.",
            )
        )
    if w25 and w25s0:
        out.append(
            (
                "Attention sinks are essential.",
                f"Without its first 4 tokens the 25% window falls from {a(w25):.1f}% to {a(w25s0):.1f}% "
                f"({store.p_text(store.p_between(w25, w25s0))}), as StreamingLLM reports.",
            )
        )
    if w50 and hh50:
        out.append(
            (
                "Following attention while reading is worse than plain recency.",
                f"At a 50% budget, heavy hitters answer {a(hh50):.1f}% against {a(w50):.1f}% for the window "
                f"({store.p_text(store.p_between(hh50, w50))}). They rank tokens before the question is read.",
            )
        )
    if snap25 and hh25:
        out.append(
            (
                "Letting the question choose fixes eviction.",
                f"SnapKV at 25% answers {a(snap25):.1f}% against {a(hh25):.1f}% for heavy hitters "
                f"({store.p_text(store.p_between(snap25, hh25))}), keeping {t.loc[snap25, 'answering']:.0f}% of the memory "
                f"while answering, but {t.loc[snap25, 'peak']:.0f}% at its peak.",
            )
        )
    elif hh25:
        out.append(("Letting the question choose: pending.", "SnapKV results appear here once run 3 finishes."))
    if int4:
        text = f"{a(int4):.1f}% correct; in most errors the model stops answering and recites filler sentences."
        if channel:
            text += (
                f" Sharing key scales per channel (KIVI) gives {a(channel):.1f}% "
                f"({store.p_text(store.p_between(channel, int4))})."
            )
        out.append(("4 bits break the model.", text))
    return out

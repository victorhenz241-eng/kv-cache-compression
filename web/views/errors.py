"""6. Error analysis: what kind of mistake each method makes, with the real answers."""

import altair as alt
import pandas as pd
import store
import streamlit as st
import ui

from src.evaluation import ERROR_CATEGORIES

PAGE = "errors"
EXPLAIN = {
    "needle evicted": "Less than half of the needle sentence was still in the cache when the question came: the model could not answer.",
    "no number in the answer": "The model wrote text instead of a number, typically reciting filler sentences.",
    "gave a distractor's number": "It gave the number of another name (a decoy hidden on purpose). The full cache does this too.",
    "digits corrupted": "The right number with one or two digits wrong (edit distance at most 2).",
    "needle kept, wrong answer": "The number was still (at least partly) in the cache, but the model did not retrieve it.",
}
COLOURS = ["#C2410C", "#3F7CC0", "#3E9C7E", "#D4A23C", "#8A6BB0"]


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 6 · Error analysis",
        "Why each method fails",
        "Every wrong answer is put in one of five categories, in a fixed order, using what we know: "
        "where the needle was, whether it was still in the cache, and what the model wrote.",
    )
    if not store.available():
        ui.callout("No results yet.", warn=True)
        return
    t = store.summary()
    methods = store.run()["test"]

    ui.section(PAGE, "s6-1")
    ui.text_table(
        pd.DataFrame(
            [(f"<b>{i}. {c}</b>", EXPLAIN[c]) for i, c in enumerate(ERROR_CATEGORIES, 1)],
            columns=["Category", "Meaning"],
        )
    )
    ui.caption(
        "Table 6.1",
        "The first category that applies wins. “Needle evicted” uses the share of needle tokens still in "
        "the cache at the end, averaged over layers.",
    )
    ui.box(
        "decision",
        "<p>Categories are assigned by code, then checked by hand on a sample of wrong answers "
        "(<code>artifacts/main/errors.csv</code> has a column for the hand-checked category). A rule "
        "anyone can rerun is better than a judgment nobody can check.</p>",
    )

    ui.section(PAGE, "s6-2")
    rows = [
        {"name": t.loc[label, "name"], "category": r["error"]}
        for label, rs in methods.items()
        for r in rs
        if r["error"]
    ]
    if rows:
        counts = pd.DataFrame(rows).value_counts().rename("count").reset_index()
        order = list(t.sort_values("accuracy").name)
        chart = (
            alt.Chart(counts)
            .mark_bar(height=16, stroke=ui.PAPER, strokeWidth=1.5)
            .encode(
                y=alt.Y(
                    "name:N", sort=order, title=None, axis=alt.Axis(labelColor=ui.INK, labelFontSize=12, labelLimit=260)
                ),
                x=alt.X("count:Q", title=f"Wrong answers out of {int(t['n'].max())}"),
                color=alt.Color(
                    "category:N",
                    scale=alt.Scale(domain=list(ERROR_CATEGORIES), range=COLOURS),
                    legend=alt.Legend(title=None, columns=2),
                ),
                order=alt.Order("category:N"),
                tooltip=["name", "category", "count"],
            )
            .properties(height=alt.Step(24))
        )
        st.altair_chart(chart, width="stretch")
        ui.caption("Figure 6.1", "Methods sorted from most to fewest mistakes.")
    total = len(rows)
    evicted = sum(r["category"] == "needle evicted" for r in rows)
    ui.box(
        "result",
        f"<ul><li>{total} wrong answers in total; <b>{evicted}</b> ({100 * evicted / max(total, 1):.0f}%) are an evicted needle.</li>"
        "<li>Every mistake of the full cache, of 8-bit and of 4-bit with keys per channel is a distractor: "
        "these compressions add no mistake of their own.</li>"
        "<li>4-bit with one scale per token fails in another way: the needle is still there, but the model no "
        "longer answers.</li></ul>",
    )

    ui.section(PAGE, "s6-3")
    c1, c2 = st.columns(2)
    labels = [label for label in methods if any(r["error"] for r in methods[label])]
    default = store.find(kind="quantized", bits=4)
    method = c1.selectbox(
        "Method",
        labels,
        index=labels.index(default) if default in labels else 0,
        format_func=lambda label: t.loc[label, "name"],
    )
    wrong = [r for r in methods[method] if r["error"]]
    kinds = [c for c in ERROR_CATEGORIES if any(r["error"] == c for r in wrong)]
    kind = c2.selectbox("Category", kinds)
    sample = [r for r in wrong if r["error"] == kind][:10]
    ui.text_table(
        pd.DataFrame(
            [
                (
                    r["expected"],
                    f"<i>{r['reply'][:120]}</i>",
                    f"{r['depth']:.1f}",
                    f"{r['length']:,}",
                    f"{100 * r['needle_kept']:.0f}%",
                )
                for r in sample
            ],
            columns=["Expected", "The model wrote", "Depth", "Length", "Needle in cache"],
        )
    )
    ui.caption(
        "Table 6.2",
        _shown(len(sample), len([r for r in wrong if r["error"] == kind])),
    )

    ui.section(PAGE, "s6-4")
    review = store.reviewed()
    if review.empty:
        ui.callout("The checked sample (<code>artifacts/main/errors_reviewed.csv</code>) is not there yet.", warn=True)
        return
    agree = int((review.agree == "yes").sum())
    st.markdown(
        f"A sample of **{len(review)} wrong answers**, drawn across every method and category (at least two per "
        "pair, seed 2026), was read one by one: question, expected number, the decoy numbers, the model's "
        "answer and how much of the needle was still cached."
    )
    ui.stats(
        [
            (f"{len(review)}", "wrong answers read one by one"),
            (f"{agree}/{len(review)}", f"automatic categories confirmed ({100 * agree / len(review):.0f}%)"),
            (str(review.method.nunique()), "methods covered"),
            (str(int((review.victor_agrees != "").sum())), "verified a second time by the author"),
        ]
    )
    changed = review[review.agree == "no"]
    if not changed.empty:
        ui.text_table(
            changed[["#", "method", "expected", "reply", "automatic_category", "reviewed_category", "note"]]
            .assign(method=changed.method.map(store.display_name))
            .rename(
                columns={
                    "method": "Method",
                    "expected": "Expected",
                    "reply": "Reply",
                    "automatic_category": "Automatic",
                    "reviewed_category": "After review",
                    "note": "Why",
                }
            )
        )
        ui.caption("Table 6.3", "Every answer whose category changed after review.")
    ui.box(
        "result",
        "<ul><li><b>Half-evicted needles.</b> The rule calls a needle kept when at least half its tokens remain; "
        "with only half the digits left, the model writes the first digit and stops. These are evictions.</li>"
        "<li><b>Corrupted distractors.</b> Under 4-bit, some numbers that look random are a decoy number with "
        "digits dropped (edit distance up to 2 from a distractor, not from the answer).</li>"
        "<li><b>Patterns the categories hide.</b> When the needle is gone, the model usually writes one digit and "
        "stops; without sinks it echoes the instruction; under 4-bit it loops or recites the filler text.</li></ul>",
        label="What the review found",
    )
    ui.box(
        "note",
        "<p>The sample was reviewed with an AI assistant, then 20 answers were verified again by the author "
        "(saved in <code>errors_reviewed.csv</code>). The automatic rule stays the one used for every count on this site; "
        "the review measures how far to trust it.</p>",
        label="How the review was done",
    )


def _shown(shown: int, total: int) -> str:
    """Caption of the answers table: all of them, or the first few of many."""
    what = "as written by the model."
    if shown == total:
        return (
            f"All {total} answers in this category, {what}"
            if total > 1
            else f"The only answer in this category, {what}"
        )
    return f"The first {shown} of {total} answers in this category, {what}"

"""7. Decisions: what was chosen at each stage, and the full decision log."""

import re

import pandas as pd
import store
import streamlit as st
import ui

PAGE = "decisions"

STAGES = [
    (
        "Topic",
        "KV cache compression for long documents, on a model small enough to run everything on one free GPU.",
        "A scam-call detection project (first topic): dropped after the professor advised a systems topic using KV caches and vLLM.",
        "One model and one family of tasks: the conclusions are about this setting, not every model.",
    ),
    (
        "Engine",
        "Our own forward pass (about 150 lines), with Hugging Face only for weights and as a reference, checked to identical logits.",
        "Hooking into the library's cache classes: less code, but the cache would not be ours to count or change.",
        "Our engine is readable, not fast: 38 ms per token against 7 ms for vLLM.",
    ),
    (
        "Tasks",
        "Needle-in-a-haystack questions generated offline, with known depth, length and distractors; WikiText-103 for realism and perplexity.",
        "LongBench or other benchmark suites: realistic, but an error could not be traced to whether the fact was kept.",
        "Retrieval of one fact is narrower than summarising or reasoning over a long text.",
    ),
    (
        "Evaluation",
        "Tuning on 60 validation questions only; 120 test questions used once; paired McNemar tests and bootstrap intervals.",
        "Reporting accuracies alone: two methods within a few points could not be told apart.",
        "120 questions give intervals of about ±7 points: only large gaps are conclusive.",
    ),
    (
        "Methods",
        "Full cache and no cache as baselines; sliding window, heavy hitters and 8/4-bit quantization on one harness; "
        "then two published fixes for the failures run 2 revealed (SnapKV, per-channel keys).",
        "Inventing a new method: more novel, but the course values understanding and fair comparison over novelty.",
        "Fixes were chosen after seeing the test results; they are evaluated with their papers' settings, untuned, to limit that bias.",
    ),
]


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 7 · Decisions",
        "What we chose, what we rejected, and why",
        "Every choice in the project, with the alternative we did not take and what our choice costs.",
    )

    ui.section(PAGE, "s7-1")
    ui.text_table(pd.DataFrame([(f"<b>{s}</b>", c) for s, c, *_ in STAGES], columns=["Stage", "Main choice"]))
    for stage, choice, alternative, cost in STAGES:
        with st.expander(f"{stage} · details"):
            ui.box("decision", f"<p>{choice}</p>", label="Choice")
            ui.box("note", f"<p>{alternative}</p>", label="Alternative considered and rejected")
            ui.box("limit", f"<p>{cost}</p>", label="Consequence or limitation")

    ui.section(PAGE, "s7-2")
    log = store.decisions()
    st.markdown(
        "Read live from <code>docs/LOG.md</code>: every decision, numbered, with its reason.", unsafe_allow_html=True
    )
    current = None
    for run, number, decision, reason in log:
        if run != current:
            st.markdown(f"**{_undated(run)}**")
            current = run
        with st.expander(f"{number}. {decision}"):
            ui.html(f"<p>{reason}</p>")


def _undated(title: str) -> str:
    """A log heading without its date: "Run 1 (3 December 2026): offline" -> "Run 1: offline"."""
    return re.sub(r" \(\d{1,2} \w+ \d{4}\)", "", title)

"""2. Model & tasks: the model, the needle tasks, the splits, real text, and the engine check."""

import html

import pandas as pd
import store
import streamlit as st
import ui

from src.preprocessing import synthetic_sentences

PAGE = "tasks"


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 2 · Model & tasks",
        "A small model and questions we can explain",
        "What is measured, on which model, and why each wrong answer can be traced to its cause.",
    )

    ui.section(PAGE, "s2-1")
    st.markdown(
        "We use **Qwen2.5-0.5B-Instruct**: small enough for a laptop or a free GPU, recent, open "
        "(Apache 2.0), and it reads up to 32,000 tokens. Its cache is already compact: 14 query heads "
        "share only 2 key-value heads (*grouped-query attention*), which is why its cache is small "
        "per token and why every saving must come from the methods below."
    )
    ui.text_table(
        pd.DataFrame(
            [
                ("Layers", "24"),
                ("Query heads / key-value heads", "14 / 2 (grouped-query attention)"),
                ("Size of each head", "64 numbers"),
                ("Position encoding", "Rotary (RoPE), applied before keys are stored"),
                ("Cache per token (fp32)", f"{store.QWEN.full_cache_bytes(1, 4) / 1024:.0f} KB"),
                ("Parameters", "0.5 billion (about 1 GB in 16-bit)"),
            ],
            columns=["Property", "Value"],
        )
    )
    ui.caption("Table 2.1", "Shapes read from the model's configuration; the cache size follows from them.")
    ui.box(
        "decision",
        "<p>One small model rather than a large one. A 0.5B model lets every method run on all 120 "
        "questions on one free GPU in under an hour, and keeps the engine readable. The cost: results "
        "may differ on larger models (see Method &amp; limits).</p>",
    )

    ui.section(PAGE, "s2-2")
    st.markdown(
        "Each question hides a **needle**, a 5-digit number, in a **haystack** of filler sentences, "
        "then asks for it. Move the needle:"
    )
    depth = st.slider("Where the needle is hidden (0 = start, 1 = end)", 0.1, 0.9, 0.5, 0.2)
    sentences = synthetic_sentences(12, 7)
    parts = [html.escape(s) for s in sentences]
    parts.insert(round(depth * len(parts)), "<mark>The special magic number is 48152. Remember it.</mark>")
    ui.html(f'<div class="doc">{" ".join(parts)}<br><br><b>Question.</b> What is the special magic number?</div>')
    ui.caption("Figure 2.1", "A shortened pass-key task. Real tasks are 1,000, 2,000 or 4,000 tokens long.")
    ui.text_table(
        pd.DataFrame(
            [
                ("<b>Pass key</b>", "One number hidden in filler text.", "Can the method keep one fact?"),
                (
                    "<b>Multi-key</b>",
                    "Four numbers for four names; the question asks for one.",
                    "Can it keep the right fact when other names have numbers too (decoys)?",
                ),
                (
                    "<b>Depth</b>",
                    "0.1, 0.3, 0.5, 0.7, 0.9 of the text.",
                    "Does it remember the start, the middle, the end?",
                ),
                ("<b>Length</b>", "1,000, 2,000, 4,000 tokens.", "Does it degrade with longer texts?"),
                (
                    "<b>Question position</b>",
                    "After the text, or before and after.",
                    "Does knowing the question early help?",
                ),
            ],
            columns=["Factor", "Levels", "What it tests"],
        )
    )
    ui.caption(
        "Table 2.2",
        "Every combination appears twice in the test set: 2 kinds × 3 lengths × 5 depths × 2 positions × 2 = 120 questions.",
    )
    ui.box(
        "definition",
        "<p><b>Needle-in-a-haystack</b>: a long text with one known fact hidden in it (Mohtashami and "
        "Jaggi, 2023; RULER, Hsieh et al., 2024). Because we know where the fact is, we can check, for "
        "each wrong answer, whether the fact was still in the cache.</p>",
    )

    ui.section(PAGE, "s2-3")
    st.markdown(
        "Validation and test questions come from different random seeds, so no test question influences "
        "any setting. Settings were tuned on **60 validation questions** at a 25% memory budget; the "
        "choice is the best validation accuracy, ties going to the first setting listed."
    )
    tuning = store.run()["tuning"].get("details", [])
    if tuning:
        rows = []
        for entry in tuning:
            chosen = max(entry["scores"], key=entry["scores"].get)  # first of equal scores, as in tuning
            rows += [
                (entry["kind"].replace("_", " "), label, f"{100 * score:.1f}%", "✓" if label == chosen else "")
                for label, score in entry["scores"].items()
            ]
        ui.text_table(pd.DataFrame(rows, columns=["Method", "Setting", "Validation accuracy", "Chosen"]))
        ui.caption(
            "Table 2.3",
            "Tuning results, read from <code>artifacts/main/tuning.json</code>. New methods added in run 3 use their papers' settings, untuned.",
        )

    ui.section(PAGE, "s2-4")
    st.markdown(
        "Synthetic filler is predictable. Two checks use real text from **WikiText-103** (Wikipedia):\n"
        "- **Real-text needles**: the same pass-key and multi-key tasks, with Wikipedia sentences as "
        "the haystack (20 questions per method).\n"
        "- **Perplexity**: how surprised the model is by 8 Wikipedia passages of 2,048 tokens, read in "
        "chunks through the compressed cache. Lower is better; a broken cache shows up as a jump."
    )

    ui.section(PAGE, "s2-5")
    st.markdown(
        "Every number on this site depends on our hand-written engine being exact. Before any experiment "
        "we compare it with Hugging Face's implementation on the real weights."
    )
    ui.box(
        "result",
        "<ul><li>Largest difference in output scores (logits): <b>0.0</b> on four prompts.</li>"
        "<li>Greedy generations: <b>identical</b> on all four, once Qwen's default repetition penalty "
        "(1.1) is switched off in the reference.</li>"
        "<li>vLLM, a separate engine, scores the same 91.7% on the test questions.</li></ul>",
    )
    ui.box(
        "note",
        "<p>The first check failed: the logits matched, the generated words did not. The cause was "
        "the reference, not our engine: Qwen's generation settings apply a repetition penalty even "
        "without sampling. Found, explained and fixed before any result was produced (decision 17).</p>",
        label="What went wrong first",
    )

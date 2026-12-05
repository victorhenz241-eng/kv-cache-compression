"""8. Method & limits: notation, formulas, statistics, limits and how to reproduce every number."""

import store
import streamlit as st
import ui

PAGE = "method"

LIMITS = [
    (
        "One small model",
        "Qwen2.5-0.5B only. Larger models have more heads and may spread information differently; the ranking of methods could change.",
    ),
    (
        "Retrieval of one fact",
        "Needle tasks test whether one fact survives. Summaries, multi-step reasoning or code may need other parts of the cache.",
    ),
    (
        "One decision per layer",
        "Eviction keeps the same tokens for all heads of a layer; the papers decide per head, which may keep more useful tokens.",
    ),
    (
        "Peak memory includes a chunk",
        "Streaming eviction reads 256 tokens before evicting, so the peak is the budget plus one chunk (a 25% budget peaks near 39%).",
    ),
    (
        "Speed is not optimised",
        "Our quantized caches rebuild full numbers at every step and are slower; real gains need fused GPU code.",
    ),
    (
        "Fixes chosen after seeing results",
        "SnapKV and per-channel keys were added after run 2; they use their papers' settings, untuned, but the choice to test them was informed by the test set.",
    ),
    (
        "120 questions",
        "95% intervals are about ±7 points; only large gaps are conclusive, which is why each comparison is paired and tested.",
    ),
]


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 8 · Method & limits",
        "Exact definitions, honest limits",
        "Everything needed to check, criticise or rerun the study.",
    )

    ui.section(PAGE, "s8-1")
    st.markdown(
        "| Symbol | Meaning |\n|---|---|\n"
        "| $L$ | number of layers (24) |\n"
        "| $H_{kv}$ | key-value heads per layer (2) |\n"
        "| $d$ | size of each head (64) |\n"
        "| $n$ | tokens in the cache |\n"
        "| $q, K, V$ | query of the new token; keys and values of the cached tokens |\n"
        "| $B$ | memory budget, as a share of the prompt length |\n"
        "| $b$ | bits per number (16, 8 or 4) |"
    )

    ui.section(PAGE, "s8-2")
    st.latex(r"\text{cache bytes} = 2 \cdot L \cdot H_{kv} \cdot d \cdot n \cdot \tfrac{b}{8}")
    st.markdown(
        f"For Qwen2.5-0.5B in fp32 that is {store.QWEN.full_cache_bytes(1, 4) // 1024} KB per token. Quantized "
        "caches add one minimum and one step size (fp16) per group of 32 numbers; heavy hitters add one "
        "score (fp32) per kept token and layer. All of it is counted."
    )
    st.latex(
        r"s = \frac{\max_g x - \min_g x}{2^{b}-1}, \qquad \text{code} = \operatorname{round}\!\Big(\frac{x - \min_g x}{s}\Big), \qquad \hat x = \min_g x + s \cdot \text{code}"
    )
    st.markdown(
        "For SnapKV, each token $j$ before the observation window $W$ (the last 32 prompt tokens) gets the score"
    )
    st.latex(r"\text{score}_j = \operatorname{avgpool}_7\Big(\sum_{h}\sum_{i \in W} \alpha_{h,i,j}\Big)")
    st.markdown("and the best $B \\cdot n - |W|$ tokens are kept, together with $W$.")

    ui.section(PAGE, "s8-3")
    ui.box(
        "definition",
        "<p><b>Exact McNemar test.</b> Two methods answer the same questions. Only questions where exactly one "
        "is right carry information; if the methods were equal, each such question would favour either with "
        "probability ½. The two-sided p-value is twice the binomial tail of the smaller count.</p>",
    )
    ui.box(
        "definition",
        "<p><b>Bootstrap interval.</b> The 120 right/wrong outcomes are resampled with replacement 2,000 times; "
        "the 2.5th and 97.5th percentiles of the resampled accuracy give the 95% interval.</p>",
    )
    st.markdown(
        "- Every method answers the same questions, so comparisons are **paired**.\n"
        "- Seeds are fixed (13 for the run, 1001 for validation, 2002 for test).\n"
        "- Decoding is greedy, so answers are deterministic for a given cache."
    )

    ui.section(PAGE, "s8-4")
    for title, text in LIMITS:
        with st.expander(title):
            st.markdown(text)

    ui.section(PAGE, "s8-5")
    st.markdown(
        "- **Quiet wrong answers.** A compressed cache does not fail loudly: under eviction the model mostly "
        "writes a single digit and stops, SnapKV gives a number one digit off, and perplexity barely moves. "
        "Anyone deploying "
        "compression should test retrieval on their own documents, not only perplexity.\n"
        "- **Who gains.** Smaller caches let one GPU serve more people or longer documents, which lowers the "
        "cost and energy of each answer. The same saving can be spent on serving more requests, so the total "
        "energy used need not fall.\n"
        "- **Data and licences.** No personal data: the haystacks are generated or taken from WikiText-103 "
        "(Wikipedia, CC BY-SA). Qwen2.5-0.5B-Instruct is released under Apache 2.0.\n"
        "- **Compute.** Every experiment ran on one free Colab T4 GPU, about an hour per full run."
    )

    ui.section(PAGE, "s8-6")
    st.code(
        "make setup          # Python environment\n"
        "make test           # 83 tests, offline, tiny random model\n"
        "make check-model    # our engine against Hugging Face on the real weights\n"
        "make data           # WikiText-103 and the saved tasks\n"
        "make experiments    # every stage; resumable; about 1 hour on a T4\n"
        "make report         # results.md and charts from the saved answers\n"
        "make demo           # this site on http://localhost:8501",
        language="bash",
    )
    ui.callout(
        f"Every answer of every method is saved in <code>artifacts/main/runs/</code>; this site and the "
        f'report read those files. Code: <a href="{store.REPOSITORY}">{store.REPOSITORY.removeprefix("https://")}</a>.'
    )

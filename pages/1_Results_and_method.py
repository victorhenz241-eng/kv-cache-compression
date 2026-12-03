"""Results and method: what the project measures, how, what came out, and why each decision was taken.

Reads the saved results in ``artifacts/main`` (or the folder in ``KVC_RESULTS``),
so a new run shows up here without touching this page.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from models.utils import ModelShape
from src.evaluation import ERROR_CATEGORIES, accuracy_by, mcnemar_p_value, paired, summarise
from src.preprocessing import synthetic_sentences
from src.reporting import load_stage
from src.training import read_rows

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("KVC_RESULTS", ROOT / "artifacts" / "main"))
LOG = ROOT / "docs" / "LOG.md"
INK, MUTED, ACCENT = "#191919", "#666666", "#257de0"
QWEN = ModelShape(n_layers=24, n_heads=14, n_kv_heads=2, head_dim=64)
LLAMA8B = ModelShape(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128)


# One entry per method family: colour and shape (shape repeats the colour for colour-blind readers),
# what it keeps, the idea, where it comes from, and why it is in the project.
FAMILIES = {
    "full": dict(
        name="Full cache",
        color="#257de0",
        shape="circle",
        paper="Vaswani et al., 2017",
        keeps="Everything, at full precision.",
        idea="The reference: what the model does without any compression.",
        why="Every other method is compared with it, task by task.",
    ),
    "window": dict(
        name="Sliding window",
        color="#f47230",
        shape="square",
        paper="StreamingLLM, Xiao et al., 2024",
        keeps="The first few words (attention sinks) and the most recent ones.",
        idea="Forget the oldest words first, like a conversation where you only remember the last minutes.",
        why="The simplest eviction rule; the baseline any smarter rule must beat.",
    ),
    "heavy_hitter": dict(
        name="Heavy hitters",
        color="#00b894",
        shape="triangle-up",
        paper="H2O, Zhang et al., 2023",
        keeps="Sinks, recent words, and the words that received the most attention so far.",
        idea="Words the model kept looking at must be important, so keep them.",
        why="The best-known attention-guided rule. It decides while reading, before the question arrives.",
    ),
    "snapkv": dict(
        name="SnapKV (question-aware)",
        color="#6a4ce2",
        shape="diamond",
        paper="SnapKV, Li et al., 2024",
        keeps="The question, and the words the question looks at most (with their neighbours).",
        idea="Read everything first; then let the question decide what is worth remembering.",
        why="Added after run 2 showed heavy hitters lose the needle because they choose before the question.",
    ),
    "quantized": dict(
        name="Quantized (8 or 4 bits)",
        color="#f2a600",
        shape="cross",
        paper="KIVI, Liu et al., 2024",
        keeps="Every word, but each number rounded to 256 (8-bit) or 16 (4-bit) levels; the newest words stay exact.",
        idea="Instead of forgetting words, remember all of them less precisely.",
        why="The other big family of methods. Run 3 adds KIVI's per-channel rounding for keys.",
    ),
    "no_cache": dict(
        name="No cache",
        color="#666666",
        shape="stroke",
        paper="",
        keeps="Nothing: the whole text is re-read for every new word.",
        idea="Shows what the cache is for: same answers, about 9 times slower.",
        why="Speed baseline only (20 tasks).",
    ),
}
ERROR_HELP = {
    "needle evicted": "The secret number was thrown out of memory, so the model could not know it.",
    "no number in the answer": "The model stopped answering and wrote text instead (typical of broken 4-bit memory).",
    "gave a distractor's number": "It picked one of the look-alike numbers hidden on purpose. Even the full model does this.",
    "digits corrupted": "Right number, a digit or two wrong.",
    "needle kept, wrong answer": "The number was still in memory but the model did not find it.",
}

st.set_page_config(page_title="KV Cache Lab: results and method", layout="wide")
st.markdown(
    f"""<style>
  #MainMenu, footer {{ visibility: hidden; }}
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  .lede {{ color: {MUTED}; font-size: 1.05rem; max-width: 50rem; }}
  .card {{ border: 1px solid #e7e5e4; border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 0.8rem; }}
  .card h4 {{ margin: 0 0 0.3rem; }} .card p {{ margin: 0.15rem 0; color: {INK}; font-size: 0.93rem; }}
  .card .k {{ color: {MUTED}; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  .strip {{ display: flex; gap: 3px; margin: 0.4rem 0 0.2rem; }}
  .tok {{ flex: 1 1 0; min-width: 5px; height: 22px; border-radius: 3px; background: #e7e5e4; }}
  .tok.kept {{ background: {ACCENT}; }} .tok.blur {{ background: #9cc3f0; }}
  .tok.needle {{ outline: 2px solid #c0392b; outline-offset: 1px; }}
  .tok.q {{ background: #191919; }}
  .doc {{ border: 1px solid #e7e5e4; border-radius: 12px; padding: 0.8rem 1rem; font-size: 0.9rem; line-height: 1.7; }}
  .doc mark {{ background: #e3efff; box-shadow: 0 0 0 1px {ACCENT}; border-radius: 3px; }}
</style>""",
    unsafe_allow_html=True,
)


def short_name(spec: dict) -> str:
    """Readable name for charts: "Window 25%", "H2O 25%, no sinks", "4-bit, per-channel keys"."""
    kind, budget = spec["kind"], f"{spec.get('budget', 1):.0%}"
    if kind in ("full", "no_cache"):
        return FAMILIES[kind]["name"]
    if kind in ("window", "heavy_hitter"):
        name = ("Window " if kind == "window" else "H2O ") + budget
        return name + (", no sinks" if spec.get("n_sink") == 0 else "")
    if kind == "snapkv":
        return f"SnapKV {budget}"
    name = f"{spec['bits']}-bit"
    if spec.get("key_axis") == "channel":
        name += ", per-channel keys"
    return name + (", no exact tail" if spec.get("residual") == 0 else "")


def family_of(spec: dict) -> str:
    """Family key of a result row's method spec."""
    return spec["kind"]


@st.cache_data(show_spinner=False)
def load(results: str) -> dict:
    """Every saved result the page needs, read once."""
    out = Path(results)
    vllm = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("vllm_results*.json"))]
    return {
        "test": load_stage(out, "test"),
        "real_text": load_stage(out, "real_text"),
        "perplexity": read_rows(out / "runs" / "perplexity.jsonl"),
        "vllm": vllm,
    }


def summary_table(methods: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per method: accuracy, memory, speed, significance against the full cache."""
    reference = methods.get("full", [])
    records = []
    for label, rows in methods.items():
        s = summarise(rows, lambda r: r["full_cache_bytes"])
        p_value = mcnemar_p_value(*paired(rows, reference)) if reference and label != "full" else None
        records.append(
            {
                "Method": short_name(rows[0]["spec"]),
                "Label": label,
                "family": family_of(rows[0]["spec"]),
                "Family": FAMILIES[family_of(rows[0]["spec"])]["name"],
                "Tasks": s["n_tasks"],
                "Accuracy (%)": 100 * s["accuracy"],
                "CI low": 100 * s["accuracy_ci95"][0],
                "CI high": 100 * s["accuracy_ci95"][1],
                "Peak memory (% of full)": 100 * s["memory_vs_full"],
                "Memory while answering (% of full)": 100 * s["answering_vs_full"],
                "ms per word": s["ms_per_token"],
                "Secret number still in memory (%)": 100 * s["needle_kept"],
                "p vs full": p_value,
            }
        )
    return pd.DataFrame.from_records(records)


def decisions(path: Path) -> list[tuple[str, str, str, str]]:
    """(run title, number, decision, reason) for every row of the work log's tables."""
    rows, run = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            run = line[3:]
        match = re.match(r"\|\s*(\d+)\s*\|(.*)\|(.*)\|\s*$", line)
        if match:
            rows.append((run, match[1], match[2].strip(), match[3].strip()))
    return rows


def token_strip(kind: str, n: int, budget: float, needle: int) -> str:
    """HTML strip of n words: which ones a method keeps, on a made-up attention pattern."""
    keep = max(4, round(budget * n))
    question = set(range(n - 4, n))
    if kind == "window":
        kept = set(range(2)) | set(range(n - (keep - 2), n))
    elif kind == "heavy_hitter":
        # attention accumulated while reading favours early words (they are seen by more later words)
        scores = {i: (n - i) + (3 if i % 7 == 0 else 0) for i in range(2, n - keep // 2)}
        top = sorted(scores, key=scores.get, reverse=True)[: keep - 2 - keep // 2]
        kept = set(range(2)) | set(top) | set(range(n - keep // 2, n))
    elif kind == "snapkv":
        # the question looks at the needle and, a little, at a few random words
        others = [i for i in range(0, n - 4) if i % 9 == 4][: max(0, keep - 4 - 3)]
        kept = question | {needle - 1, needle, needle + 1} | set(others)
    else:
        kept = set(range(n))
    cells = []
    for i in range(n):
        cls = "tok"
        if i in kept:
            cls += " blur" if kind == "quantized" and i < n - 4 else " kept"
        if kind != "quantized" and i in question and i in kept:
            cls += " q"
        if i == needle:
            cls += " needle"
        cells.append(f'<div class="{cls}" title="word {i}"></div>')
    return f'<div class="strip">{"".join(cells)}</div>'


data = load(str(RESULTS))
st.title("How much can a language model forget and still answer?")
st.markdown(
    '<p class="lede">While it reads, a language model keeps notes on every word it has seen: the '
    "<b>KV cache</b>. The notes grow with the document and soon take more memory than the model itself. "
    "This project rewrites a small model (Qwen2.5-0.5B) by hand, tries five ways to shrink those notes, and "
    "measures what each one costs in correct answers.</p>",
    unsafe_allow_html=True,
)
if not data["test"]:
    st.warning(f"No results found in `{RESULTS}`. Run `make experiments` first.")
    st.stop()

tabs = st.tabs(
    ["1 · The problem", "2 · How we test", "3 · The methods", "4 · Results", "5 · Why methods fail", "6 · Decisions"]
)

with tabs[0]:
    st.subheader("The notes grow with every word")
    st.write(
        "For each word, each of the model's layers stores two lists of numbers (a *key* and a *value*), so "
        "later words can look back at it. Memory grows in a straight line with the length of the text."
    )
    left, right = st.columns([1, 2])
    with left:
        words = st.select_slider(
            "Length of the document (tokens, about ¾ of a word each)",
            options=[1_000, 4_000, 16_000, 32_000, 128_000],
            value=32_000,
        )
        precision = st.radio("Precision of each number", ["32-bit", "16-bit", "8-bit", "4-bit"], index=1)
        users = st.slider("People using the model at the same time", 1, 64, 8)
    bits = int(precision.split("-")[0])
    with right:
        rows = []
        for model, shape, weights_gb in (("Qwen2.5-0.5B (this project)", QWEN, 1.0), ("Llama-3-8B", LLAMA8B, 16.0)):
            per_user = shape.full_cache_bytes(words, 4) * bits / 32 / 2**30
            rows.append(
                {"Model": model, "Notes, 1 person (GB)": per_user, "Notes, everyone (GB)": per_user * users,
                 "Weights (GB)": weights_gb}
            )  # fmt: skip
        st.dataframe(pd.DataFrame(rows).style.format(precision=2), hide_index=True, width="stretch")
        st.caption(
            "Formula: 2 (key and value) × layers × KV heads × head size × tokens × bytes per number. "
            "A free Colab GPU has 15 GB."
        )
    st.info(
        "**The question of the project:** can we keep fewer notes, or smaller ones, and still answer questions "
        "about the document correctly?"
    )

with tabs[1]:
    st.subheader("A needle in a haystack")
    st.write(
        "We hide a secret number in a long, boring text and ask for it at the end. If the model's notes still "
        "hold the number, it can answer. Because we know exactly where the number is, every wrong answer can be "
        "explained."
    )
    depth = st.slider("Where the secret number is hidden (0 = start, 1 = end)", 0.1, 0.9, 0.5, 0.2)
    sentences = synthetic_sentences(14, 7)
    at = round(depth * len(sentences))
    parts = [html.escape(s) for s in sentences]
    parts.insert(at, "<mark>The special magic number is 48152. Remember it.</mark>")
    st.markdown(
        f'<div class="doc">{" ".join(parts)}<br><br><b>Question:</b> What is the special magic number?</div>',
        unsafe_allow_html=True,
    )
    a, b, c, d = st.columns(4)
    a.metric("Test questions per method", "120")
    b.metric("Document lengths", "1k, 2k, 4k tokens")
    c.metric("Needle positions", "5 depths")
    d.metric("Look-alike numbers", "3 (multi-key tasks)")
    st.write(
        "Half the tasks hide a single number (*pass key*); the other half hide four numbers for four names and "
        "ask for one (*multi-key*, harder). Half put the question after the document, half before and after. "
        "Settings were tuned on 60 separate validation questions; the 120 test questions were used only once. "
        "We also test on real Wikipedia text and measure perplexity (how surprised the model is by real text)."
    )

with tabs[2]:
    st.subheader("Five ways to shrink the notes")
    columns = st.columns(2)
    for i, key in enumerate(("full", "window", "heavy_hitter", "snapkv", "quantized")):
        f = FAMILIES[key]
        columns[i % 2].markdown(
            f'<div class="card"><h4 style="color:{f["color"]}">{f["name"]}</h4>'
            f"<p><b>Keeps:</b> {f['keeps']}</p><p><b>Idea:</b> {f['idea']}</p>"
            f'<p><b>Why it is here:</b> {f["why"]}</p><p class="k">{f["paper"]}</p></div>',
            unsafe_allow_html=True,
        )
    st.subheader("Try it: which words does each method keep?")
    st.caption(
        "A made-up document of 60 words. Blue: kept. Light blue: kept but rounded. Black: the question. Red outline: the secret number."
    )
    c1, c2, c3 = st.columns(3)
    shown = c1.selectbox(
        "Method", ["window", "heavy_hitter", "snapkv", "quantized"], format_func=lambda k: FAMILIES[k]["name"]
    )
    share = c2.slider("Memory budget", 0.1, 0.6, 0.25, 0.05, format="%.2f")
    needle_at = c3.slider("Position of the secret number", 3, 52, 25)
    st.markdown(token_strip(shown, 60, share, needle_at), unsafe_allow_html=True)
    if shown == "heavy_hitter":
        st.caption(
            "Early words collect attention from every later word, so they look important; the needle in the middle is dropped."
        )
    elif shown == "snapkv":
        st.caption(
            "The question points at the needle, so it is kept wherever it is, at the cost of holding the whole text once while reading."
        )
    elif shown == "window":
        st.caption("Only the needle near the end survives.")

with tabs[3]:
    table = summary_table(data["test"])
    st.subheader("Accuracy against memory")
    c1, c2 = st.columns([2, 3])
    memory = c1.radio(
        "Memory measured",
        ["Peak memory (% of full)", "Memory while answering (% of full)"],
        help="Peak: the most memory used at any moment, including while reading. "
        "While answering: what is left once the document is read (SnapKV only saves here).",
    )
    all_families = list(dict.fromkeys(table["Family"]))
    families = c2.multiselect(
        "Families", all_families, default=[f for f in all_families if f != FAMILIES["no_cache"]["name"]]
    )
    ablations = c1.checkbox("Show ablations (no sinks, no exact tail)", value=False)
    is_ablation = table["Method"].str.contains("no sinks|no exact tail")
    shown_table = table[table["Family"].isin(families) & (ablations | ~is_ablation)].copy()
    # methods that land on the same spot share one label instead of overprinting
    spot = shown_table[memory].round(0).astype(str) + "/" + shown_table["Accuracy (%)"].round(0).astype(str)
    shown_table["Tag"] = shown_table.groupby(spot)["Method"].transform(lambda names: " · ".join(names))
    shown_table.loc[spot.duplicated(), "Tag"] = ""
    order = [FAMILIES[k]["name"] for k in FAMILIES if FAMILIES[k]["name"] in families]
    base = alt.Chart(shown_table).encode(
        x=alt.X(f"{memory}:Q", title=memory, scale=alt.Scale(domain=[0, 105])),
        y=alt.Y("Accuracy (%):Q", title="Correct answers (%)", scale=alt.Scale(domain=[0, 102])),
    )
    colours = alt.Scale(domain=order, range=[f["color"] for f in FAMILIES.values() if f["name"] in order])
    colour = alt.Color("Family:N", scale=colours, legend=alt.Legend(orient="bottom", title=None))
    shape = alt.Shape("Family:N", scale=alt.Scale(domain=order, range=[f["shape"] for f in FAMILIES.values() if f["name"] in order]),
                      legend=None)  # fmt: skip
    points = base.mark_point(size=140, filled=True, opacity=0.9).encode(
        color=colour,
        shape=shape,
        tooltip=["Method", alt.Tooltip("Accuracy (%):Q", format=".1f"), alt.Tooltip("CI low:Q", format=".1f"),
                 alt.Tooltip("CI high:Q", format=".1f"), alt.Tooltip(f"{memory}:Q", format=".0f"),
                 alt.Tooltip("ms per word:Q", format=".0f"), alt.Tooltip("p vs full:Q", format=".2g")],
    )  # fmt: skip
    bars = base.mark_rule(strokeWidth=2, opacity=0.35).encode(
        y="CI low:Q", y2="CI high:Q", color=alt.Color("Family:N", scale=colours, legend=None)
    )
    labels = base.mark_text(align="left", dx=10, fontSize=11, color=MUTED).encode(text="Tag")
    st.altair_chart((bars + points + labels).properties(height=440), width="stretch")
    st.caption(
        "Each mark is one method on the same 120 questions; the faint line is its 95% confidence interval. Hover for details."
    )
    with st.expander("Full table"):
        st.dataframe(
            shown_table.drop(columns=["family", "Tag"]).style.format(
                precision=1, subset=pd.IndexSlice[:, shown_table.columns[5:-2]]
            ),
            hide_index=True,
            width="stretch",
        )
    st.subheader("Where was the needle?")
    picks = st.multiselect(
        "Methods",
        list(data["test"]),
        format_func=lambda m: short_name(data["test"][m][0]["spec"]),
        default=[
            m
            for m in data["test"]
            if m
            in (
                "full",
                "window 25% sink4",
                "heavy-hitter 25% sink4 recent0.50",
                "snapkv 25% w32",
                "int8 g32 r32",
                "int4 g32 r32",
            )
        ],
    )
    depth_rows = [
        {"Method": short_name(data["test"][m][0]["spec"]), "Depth": float(d), "Accuracy (%)": 100 * a} for m in picks for d, a in accuracy_by(data["test"][m], "depth").items()
    ]  # fmt: skip
    if depth_rows:
        lines = alt.Chart(pd.DataFrame(depth_rows)).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
            x=alt.X("Depth:Q", title="Position of the needle in the document (0 = start, 1 = end)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[0, 102])),
            color=alt.Color("Method:N", legend=alt.Legend(orient="bottom", title=None, columns=3)),
            tooltip=["Method", "Depth", alt.Tooltip("Accuracy (%):Q", format=".0f")],
        )  # fmt: skip
        st.altair_chart(lines.properties(height=340), width="stretch")
    if data["vllm"]:
        st.subheader("Against vLLM, the production engine")
        v = data["vllm"][0]
        full = table[table["Label"] == "full"].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{100 * v['accuracy']:.1f}%", f"ours {full['Accuracy (%)']:.1f}%", delta_color="off")
        b.metric("Time to first word", f"{1000 * v['ttft_s_median']:.0f} ms", "ours ≈ 1 s", delta_color="off")
        c.metric(
            "Time per word",
            f"{v['ms_per_token_median']:.1f} ms",
            f"ours {full['ms per word']:.0f} ms",
            delta_color="off",
        )
        st.caption(
            "Same answers on every question type, much faster: vLLM uses fused GPU code and 16-bit numbers. Our engine is built to be read and changed."
        )
    if data["perplexity"]:
        st.subheader("On real text: how surprised is the model?")
        ppl = pd.DataFrame(data["perplexity"]).groupby("method", sort=False)["perplexity"].mean().reset_index()
        st.altair_chart(
            alt.Chart(ppl).mark_bar(cornerRadiusEnd=4, color=ACCENT).encode(
                x=alt.X("perplexity:Q", title="Perplexity on Wikipedia text (lower is better)"),
                y=alt.Y("method:N", sort=None, title=None),
                tooltip=["method", alt.Tooltip("perplexity:Q", format=".2f")],
            ).properties(height=28 * len(ppl)),
            width="stretch",
        )  # fmt: skip

with tabs[4]:
    st.subheader("What kind of mistakes?")
    counts = [
        {"Method": short_name(rows[0]["spec"]), "Mistake": r["error"], "Count": 1}
        for rows in data["test"].values()
        for r in rows
        if r["error"]
    ]
    if counts:
        errors = pd.DataFrame(counts).groupby(["Method", "Mistake"], as_index=False)["Count"].sum()
        palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
        st.altair_chart(
            alt.Chart(errors).mark_bar(stroke="white", strokeWidth=2).encode(
                y=alt.Y("Method:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                x=alt.X("Count:Q", title="Wrong answers out of 120"),
                color=alt.Color("Mistake:N", scale=alt.Scale(domain=list(ERROR_CATEGORIES), range=palette),
                                legend=alt.Legend(orient="bottom", title=None, columns=3)),
                tooltip=["Method", "Mistake", "Count"],
            ).properties(height=alt.Step(30)),
            width="stretch",
        )  # fmt: skip
    for category, meaning in ERROR_HELP.items():
        st.markdown(f"- **{category}**: {meaning}")
    st.subheader("Read the wrong answers")
    c1, c2 = st.columns(2)
    method = c1.selectbox(
        "Method",
        list(data["test"]),
        format_func=lambda m: short_name(data["test"][m][0]["spec"]),
        index=list(data["test"]).index("int4 g32 r32") if "int4 g32 r32" in data["test"] else 0,
    )
    wrong = [r for r in data["test"][method] if r["error"]]
    kinds = sorted({r["error"] for r in wrong})
    if kinds:
        kind = c2.selectbox("Mistake", kinds)
        examples = [r for r in wrong if r["error"] == kind][:8]
        st.dataframe(
            pd.DataFrame(
                [{"Expected": r["expected"], "Model said": r["reply"], "Depth": r["depth"], "Length": r["length"],
                  "Number still in memory": f"{100 * r['needle_kept']:.0f}%"} for r in examples]
            ),
            hide_index=True,
            width="stretch",
        )  # fmt: skip
    else:
        st.success("No wrong answers for this method.")

with tabs[5]:
    st.subheader("Every decision, and why")
    st.write("Copied live from the project's work log. Each run's results led to the next decisions.")
    current = None
    for run, number, decision, reason in decisions(LOG):
        if run != current:
            st.markdown(f"**{run}**")
            current = run
        with st.expander(f"{number}. {decision}"):
            st.write(reason)
    st.subheader("Limits of this study")
    st.markdown(
        "- One small model (0.5B parameters); bigger models may behave differently.\n"
        "- Synthetic needle tasks measure recall of one fact, not summarising or reasoning.\n"
        "- One eviction decision per layer, shared by all heads (the papers decide per head).\n"
        "- Our quantized cache is slower, not faster: real speed-ups need fused GPU code like vLLM's.\n"
        "- Peak memory for streaming eviction includes one 256-token chunk being read on top of the budget."
    )

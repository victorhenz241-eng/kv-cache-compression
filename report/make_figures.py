"""Figures for the report that are not produced by src/reporting.py.

Run from the repository root:  python report/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
    }
)

OUT = Path(__file__).parent / "figures"
TEAL, PALE, INK, EMPTY, NEEDLE = "#0B5F66", "#8FC0C4", "#16181D", "#C9C6BD", "#C2410C"


def kept(kind: str, n: int = 60, budget: float = 0.25, needle: int = 25) -> tuple[set[int], set[int]]:
    """Cartoon of what each method keeps in a 60-token prompt: (kept exactly, kept but rounded)."""
    keep = round(budget * n)
    question = set(range(n - 4, n))
    if kind == "full":
        return set(range(n)), set()
    if kind == "window":
        return set(range(2)) | set(range(n - (keep - 2), n)), set()
    if kind == "heavy":
        recent = keep // 2
        scores = {i: (n - i) + (3 if i % 7 == 0 else 0) for i in range(2, n - recent)}
        top = sorted(scores, key=scores.get, reverse=True)[: keep - 2 - recent]
        return set(range(2)) | set(top) | set(range(n - recent, n)), set()
    if kind == "snapkv":
        others = [i for i in range(n - 4) if i % 9 == 4][: max(0, keep - 7)]
        return question | {needle - 1, needle, needle + 1} | set(others), set()
    return set(range(n - 4, n)), set(range(n - 4))  # quantized: newest exact, the rest rounded


def method_strips() -> None:
    """One row of 60 tokens per method: which ones the cache still holds when the question is asked."""
    rows = [
        ("Full cache", "full"),
        ("Sliding window", "window"),
        ("Heavy hitters (H2O)", "heavy"),
        ("SnapKV", "snapkv"),
        ("4-bit quantization", "quant"),
    ]
    n, needle = 60, 25
    fig, ax = plt.subplots(figsize=(6.3, 1.95))
    for r, (label, kind) in enumerate(rows):
        exact, rounded = kept(kind, n, 0.25, needle)
        y = len(rows) - 1 - r
        for i in range(n):
            if i in exact:
                colour = INK if (i >= n - 4 and kind != "quant") else TEAL
                ax.add_patch(Rectangle((i, y + 0.15), 0.82, 0.7, color=colour, lw=0))
            elif i in rounded:
                ax.add_patch(Rectangle((i, y + 0.15), 0.82, 0.7, color=PALE, lw=0))
            else:
                ax.add_patch(Rectangle((i, y + 0.15), 0.82, 0.7, fill=False, ec=EMPTY, lw=0.6))
        ax.add_patch(Rectangle((needle - 0.08, y + 0.08), 0.98, 0.84, fill=False, ec=NEEDLE, lw=1.3))
        ax.text(-1.2, y + 0.5, label, ha="right", va="center", fontsize=8)
    ax.set_xlim(-14, n + 0.5)
    ax.set_ylim(-0.75, len(rows))
    ax.axis("off")
    keys = [
        (dict(color=TEAL), "kept"),
        (dict(color=PALE), "kept but rounded"),
        (dict(fill=False, ec=EMPTY, lw=0.6), "evicted"),
        (dict(color=INK), "question"),
        (dict(fill=False, ec=NEEDLE, lw=1.3), "needle"),
    ]
    x = 0
    for style, text in keys:
        ax.add_patch(Rectangle((x, -0.62), 0.82, 0.5, **style))
        ax.text(x + 1.3, -0.37, text, va="center", fontsize=8)
        x += 3.2 + 0.95 * len(text)
    fig.savefig(OUT / "method_strips.pdf", bbox_inches="tight", pad_inches=0.02)


FAMILY = {
    "full": "#6B717B",
    "window": "#D27A50",
    "heavy_hitter": "#3E9C7E",
    "snapkv": "#8A6BB0",
    "quantized": "#3F7CC0",
}


def _name(spec: dict) -> str:
    kind, budget = spec["kind"], f"{spec.get('budget', 1):.0%}".replace("12%", "12.5%")
    if kind == "full":
        return "Full cache"
    if kind == "window":
        return f"Window {budget}"
    if kind == "heavy_hitter":
        return f"H2O {budget}"
    if kind == "snapkv":
        return f"SnapKV {budget}"
    return f"{spec['bits']}-bit" + (", keys per channel" if spec.get("key_axis") == "channel" else "")


def main_results() -> None:
    """(a) accuracy against memory while answering, peak as a hollow dot; (b) accuracy by needle depth."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.evaluation import accuracy_by, summarise
    from src.reporting import load_stage

    methods = load_stage(Path("artifacts/main"), "test")
    rows = []
    for label, answers in methods.items():
        spec = answers[0]["spec"]
        if spec["kind"] == "no_cache" or spec.get("n_sink") == 0 and spec["kind"] in ("window", "heavy_hitter"):
            continue
        if spec.get("residual") == 0:
            continue
        s = summarise(answers, lambda r: r["full_cache_bytes"])
        rows.append(
            (
                label,
                spec,
                _name(spec),
                100 * s["accuracy"],
                100 * s["accuracy_ci95"][0],
                100 * s["accuracy_ci95"][1],
                100 * s["memory_vs_full"],
                100 * s["answering_vs_full"],
            )
        )

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    # label position in data units (x, y, alignment); window and H2O at 25% share one spot and one label
    places = {
        "4-bit, keys per channel": (11, 99.5, "left"),
        "8-bit": (31.5, 93.3, "left"),
        "SnapKV 50%": (52, 86.5, "left"),
        "Full cache": (98.5, 85.5, "right"),
        "SnapKV 25%": (27, 84, "left"),
        "SnapKV 12.5%": (14.5, 45.5, "left"),
        "Window 50%": (66, 57.5, "left"),
        "4-bit": (19, 31.7, "left"),
        "Window 12.5%": (24.5, 12.5, "right"),
        "Window 25%": (41, 25, "left"),
        "H2O 50%": (66.5, 19.2, "left"),
        "H2O 12.5%": (28.8, 0.0, "left"),
    }
    texts = {"Window 25%": "Window 25%, H2O 25%"}
    for _, spec, name, acc, lo, hi, peak, answering in rows:
        colour = FAMILY[spec["kind"]]
        a.plot([answering, answering], [lo, hi], color=colour, alpha=0.35, lw=2, solid_capstyle="butt")
        if peak - answering > 1:
            a.plot([answering, peak], [acc, acc], color=colour, ls=(0, (2, 2)), lw=0.8, alpha=0.7)
            a.scatter([peak], [acc], s=22, facecolors="white", edgecolors=colour, lw=1, zorder=3)
        a.scatter([answering], [acc], s=30, color=colour, zorder=4)
        if name in places:
            x, y, ha = places[name]
            a.text(x, y, texts.get(name, name), fontsize=6.8, ha=ha, va="center", color="#333")
    a.set_xlim(0, 106)
    a.set_ylim(-4, 104)
    a.set_xlabel("Memory while answering (% of full cache)", fontsize=8)
    a.set_ylabel("Correct answers (%)", fontsize=8)
    a.set_title("(a) Accuracy against memory", fontsize=8.5, loc="left")

    picks = [
        ("Full cache", "full", None),
        ("Window 25%", "window", 0.25),
        ("H2O 25%", "heavy_hitter", 0.25),
        ("SnapKV 25%", "snapkv", 0.25),
        ("4-bit, keys per channel", "quantized", "channel"),
    ]
    styles = {"Window 25%": dict(lw=5, alpha=0.35), "H2O 25%": dict(lw=1.4)}
    for name, kind, extra in picks:
        for answers in methods.values():
            spec = answers[0]["spec"]
            if spec["kind"] != kind or spec.get("n_sink") == 0:
                continue
            if kind in ("window", "heavy_hitter", "snapkv") and abs(spec.get("budget", 1) - extra) > 1e-9:
                continue
            if kind == "quantized" and (spec.get("key_axis") != "channel" or spec.get("residual") == 0):
                continue
            by = accuracy_by(answers, "depth")
            xs = sorted(by)
            style = styles.get(name, dict(lw=1.4))
            b.plot(xs, [100 * by[x] for x in xs], marker="o", ms=3, color=FAMILY[kind], label=name, **style)
            break
    b.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    b.set_ylim(-4, 104)
    b.set_xlabel("Needle position (0 = start, 1 = end)", fontsize=8)
    b.set_title("(b) By needle position, 25% budget", fontsize=8.5, loc="left")
    b.legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.45))
    for ax in (a, b):
        ax.tick_params(labelsize=7.5)
        ax.grid(color="#E4E2DC", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "main_results.pdf", bbox_inches="tight", pad_inches=0.02)


def _full_name(spec: dict) -> str:
    name = _name(spec)
    if spec.get("n_sink") == 0 and spec["kind"] in ("window", "heavy_hitter"):
        name += ", no sinks"
    if spec.get("residual") == 0:
        name += ", no exact recent"
    return name


def error_breakdown() -> None:
    """Wrong answers of every test run, stacked by category, most to fewest."""
    import json
    from collections import Counter

    categories = [
        "needle evicted",
        "no number in the answer",
        "gave a distractor's number",
        "digits corrupted",
        "needle kept, wrong answer",
    ]
    colours = ["#C2410C", "#3F7CC0", "#3E9C7E", "#D9A441", "#8A6BB0"]
    labels = ["needle evicted", "no number", "a decoy's number", "digits corrupted", "needle kept, wrong"]
    runs = []
    for f in sorted(Path("artifacts/main/runs/test").glob("*.jsonl")):
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        if rows[0]["spec"]["kind"] == "no_cache":
            continue
        runs.append((_full_name(rows[0]["spec"]), Counter(r["error"] for r in rows if r["error"])))
    runs.sort(key=lambda x: sum(x[1].values()))
    fig, ax = plt.subplots(figsize=(6.3, 2.95))
    for i, (_name, counts) in enumerate(runs):
        left = 0
        for cat, colour in zip(categories, colours, strict=True):
            ax.barh(i, counts[cat], left=left, color=colour, height=0.68, lw=0)
            left += counts[cat]
        ax.text(left + 1.2, i, str(left), va="center", fontsize=6.8, color="#333")
    ax.set_yticks(range(len(runs)), [n for n, _ in runs], fontsize=7.2)
    ax.set_xlim(0, 128)
    ax.set_xlabel("Wrong answers out of 120 test questions", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#E4E2DC", lw=0.6)
    ax.set_axisbelow(True)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in colours]
    ax.legend(
        handles,
        labels,
        fontsize=7,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.42, 1.09),
        handlelength=1,
        columnspacing=1,
    )
    fig.savefig(OUT / "errors_by_method.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    method_strips()
    main_results()
    error_breakdown()

"""Turn saved results into the tables and charts used in the report.

Usage:
    python -m src.reporting --name main        # writes artifacts/main/results.md and charts
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from src.evaluation import (
    ERROR_CATEGORIES,
    accuracy_by,
    bootstrap_interval,
    mcnemar_p_value,
    paired,
    summarise,
)
from src.training import read_rows

FAMILIES = ("full", "window", "heavy_hitter", "quantized")
COLORS = {
    "full": "#257de0",
    "window": "#f47230",
    "heavy_hitter": "#00b894",
    "quantized": "#f2a600",
    "no_cache": "#666666",
}
INK, MUTED = "#191919", "#666666"


def load_stage(out: Path, stage: str) -> dict[str, list[dict]]:
    """Rows of one stage, grouped by method label, in file-name order."""
    return {
        rows[0]["method"]: rows for path in sorted((out / "runs" / stage).glob("*.jsonl")) if (rows := read_rows(path))
    }


def _full_bytes(row: dict) -> int:
    return row["full_cache_bytes"]


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main_table(methods: dict[str, list[dict]]) -> str:
    """Accuracy, memory, speed per method, and McNemar p-value against the full cache."""
    lines = [
        "| Method | Tasks | Accuracy [95% CI] | Peak cache vs full | Cache while answering vs full | Peak cache (MB) | Needle kept | TTFT (s) | ms/token | p vs full |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    reference = methods.get("full", [])
    for label, rows in methods.items():
        s = summarise(rows, _full_bytes)
        low, high = s["accuracy_ci95"]
        p_value = "" if label == "full" or not reference else f"{mcnemar_p_value(*paired(rows, reference)):.3g}"
        lines.append(
            f"| {label} | {s['n_tasks']} | {_pct(s['accuracy'])} [{_pct(low)}, {_pct(high)}] | {_pct(s['memory_vs_full'])} "
            f"| {_pct(s['answering_vs_full'])} | {s['peak_cache_mb']:.1f} | {_pct(s['needle_kept'])} | {s['ttft_s']:.2f} | {s['ms_per_token']:.1f} | {p_value} |"
        )
    return "\n".join(lines) + "\n"


def breakdown_table(methods: dict[str, list[dict]], key: str, title: str) -> str:
    """Accuracy per value of ``key`` (depth, length, question position) for each method."""
    values = sorted({row[key] for rows in methods.values() for row in rows})
    lines = [
        f"| Method | {' | '.join(f'{title} {v}' for v in values)} |",
        "| --- |" + " --- |" * len(values),
    ]
    for label, rows in methods.items():
        by = accuracy_by(rows, key)
        lines.append(f"| {label} | " + " | ".join(_pct(by[v]) if v in by else "" for v in values) + " |")
    return "\n".join(lines) + "\n"


def error_table(methods: dict[str, list[dict]]) -> str:
    """How many errors of each category each method made."""
    lines = [
        "| Method | Errors | " + " | ".join(ERROR_CATEGORIES) + " |",
        "| --- | --- |" + " --- |" * len(ERROR_CATEGORIES),
    ]
    for label, rows in methods.items():
        counts = Counter(r["error"] for r in rows if r["error"])
        lines.append(
            f"| {label} | {sum(counts.values())} | " + " | ".join(str(counts[c]) for c in ERROR_CATEGORIES) + " |"
        )
    return "\n".join(lines) + "\n"


def comparison_table(methods: dict[str, list[dict]], pairs: list[tuple[str, str, str]]) -> str:
    """Named ablation comparisons: accuracy of each side and the McNemar p-value."""
    lines = [
        "| Ablation | A | B | Accuracy A | Accuracy B | p |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, a, b in pairs:
        if a in methods and b in methods:
            right_a, right_b = paired(methods[a], methods[b])
            lines.append(
                f"| {name} | {a} | {b} | {_pct(mean(right_a))} | {_pct(mean(right_b))} | {mcnemar_p_value(right_a, right_b):.3g} |"
            )
    return "\n".join(lines) + "\n"


def ablation_pairs(methods: dict[str, list[dict]]) -> list[tuple[str, str, str]]:
    """The comparisons the report needs, found from the method specs present."""
    specs = {label: rows[0]["spec"] for label, rows in methods.items()}

    defaults = {"key_axis": "token"}  # result files written before a field existed

    def find(**wanted) -> list[str]:
        return [
            label for label, spec in specs.items() if all(spec.get(k, defaults.get(k)) == v for k, v in wanted.items())
        ]

    pairs = []
    for budget in (0.125, 0.25, 0.5):
        for hh in find(kind="heavy_hitter", budget=budget):
            for window in find(kind="window", budget=budget):
                if specs[hh]["n_sink"] == specs[window]["n_sink"] or (specs[hh]["n_sink"] and specs[window]["n_sink"]):
                    pairs.append((f"attention vs recency at {budget:.1%}", hh, window))
    for kind in ("window", "heavy_hitter"):
        with_sinks = [label for label in find(kind=kind, budget=0.25) if specs[label]["n_sink"] > 0]
        for no_sinks in find(kind=kind, budget=0.25, n_sink=0):
            pairs += [(f"attention sinks ({kind})", label, no_sinks) for label in with_sinks]
    per_token_4 = [label for label in find(kind="quantized", bits=4, key_axis="token") if specs[label]["residual"] > 0]
    for eight in find(kind="quantized", bits=8):
        pairs += [("8 vs 4 bits", eight, four) for four in per_token_4]
    for no_residual in find(kind="quantized", bits=4, residual=0):
        pairs += [("exact recent tokens (int4)", four, no_residual) for four in per_token_4]
    for channel in find(kind="quantized", bits=4, key_axis="channel"):
        pairs += [("keys per channel vs per token (int4)", channel, four) for four in per_token_4]
    for budget in (0.125, 0.25, 0.5):
        for snap in find(kind="snapkv", budget=budget):
            pairs += [
                (f"question-aware vs streaming eviction at {budget:.1%}", snap, hh)
                for hh in find(kind="heavy_hitter", budget=budget, n_sink=4)
            ]
    return pairs


def perplexity_table(rows: list[dict]) -> str:
    """Mean perplexity per method with a 95% bootstrap interval."""
    by_method: dict[str, list[float]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row["perplexity"])
    lines = ["| Method | Texts | Perplexity [95% CI] |", "| --- | --- | --- |"]
    for label, values in by_method.items():
        low, high = bootstrap_interval(values)
        lines.append(f"| {label} | {len(values)} | {mean(values):.2f} [{low:.2f}, {high:.2f}] |")
    return "\n".join(lines) + "\n"


def tuning_table(out: Path) -> str:
    """Validation accuracy of every tuning setting and the chosen ones."""
    path = out / "tuning.json"
    if not path.exists():
        return "No tuning stage.\n"
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "| Method kind | Setting | Validation accuracy | Chosen |",
        "| --- | --- | --- | --- |",
    ]
    for detail in report["details"]:
        best = max(detail["scores"].values())
        chosen_label = max(detail["scores"], key=detail["scores"].get)
        for label, score in detail["scores"].items():
            lines.append(
                f"| {detail['kind']} | {label} | {_pct(score)} | {'yes' if label == chosen_label and score == best else ''} |"
            )
    return "\n".join(lines) + "\n"


def vllm_section(out: Path) -> str:
    """Results of the Kaggle vLLM notebook (``vllm_results_*.json`` copied into the run folder)."""
    files = sorted(out.glob("vllm_results*.json"))
    if not files:
        return "Not run yet: run `notebooks/kaggle_vllm.ipynb` on Kaggle and copy its `vllm_results_*.json` here.\n"
    full = {r["task_id"]: r["correct"] for r in load_stage(out, "test").get("full", [])}
    lines = [
        "| KV cache dtype | GPU | Accuracy | p vs our full cache | Throughput (tokens/s, batched) | TTFT (s, median) | ms/token (median) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        theirs = data.get("per_task", {})
        shared = [task for task in theirs if task in full]
        p_value = f"{mcnemar_p_value([theirs[t] for t in shared], [full[t] for t in shared]):.3g}" if shared else ""
        lines.append(
            f"| {data['kv_cache_dtype']} | {data['gpu']} | {_pct(data['accuracy'])} | {p_value} | {data['throughput_tokens_per_s']:.0f} "
            f"| {data['ttft_s_median']:.3f} | {data['ms_per_token_median']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def _family(spec: dict) -> str:
    return spec["kind"]


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def chart_accuracy_vs_memory(methods: dict[str, list[dict]], path: Path) -> None:
    """One line per method family: accuracy against peak memory (share of the full cache)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    for family in FAMILIES:
        points = sorted(
            (
                summarise(rows, _full_bytes)["memory_vs_full"],
                summarise(rows, _full_bytes)["accuracy"],
                label,
            )
            for label, rows in methods.items()
            if _family(rows[0]["spec"]) == family
            and rows[0]["spec"].get("n_sink", 4) != 0
            and rows[0]["spec"].get("residual", 1) != 0
        )
        if not points:
            continue
        xs, ys = [100 * p[0] for p in points], [100 * p[1] for p in points]
        ax.plot(
            xs,
            ys,
            color=COLORS[family],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
            label=family.replace("_", " "),
        )
        ax.annotate(
            family.replace("_", " "),
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
            color=INK,
        )
    ax.set_xlabel("Peak cache memory, % of the full cache", color=MUTED, fontsize=9)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy against cache memory (test tasks)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_accuracy_by_depth(methods: dict[str, list[dict]], path: Path, budget: float = 0.25) -> None:
    """Where in the document each method loses the needle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = {}
    for label, rows in methods.items():
        spec = rows[0]["spec"]
        family = _family(spec)
        default_settings = spec.get("n_sink", 4) != 0 and spec.get("residual", 1) != 0
        if (
            family == "full"
            or (family in ("window", "heavy_hitter") and spec["budget"] == budget and default_settings)
            or (family == "quantized" and spec["bits"] == 4 and default_settings)
        ):
            chosen.setdefault(family, label)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    for family in FAMILIES:
        if family not in chosen:
            continue
        by = accuracy_by(methods[chosen[family]], "depth")
        xs, ys = [100 * d for d in by], [100 * a for a in by.values()]
        ax.plot(
            xs,
            ys,
            color=COLORS[family],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
            label=chosen[family],
        )
    ax.set_xlabel("Needle position in the document (% from the start)", color=MUTED, fontsize=9)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title(
        f"Accuracy by needle position (eviction budget {budget:.0%})",
        loc="left",
        fontsize=11,
        color=INK,
    )
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_report(out: Path) -> str:
    """Write ``results.md`` and the charts for one run folder; return the markdown."""
    test = load_stage(out, "test")
    sections = [
        f"# Results: {out.name}\n",
        "All numbers are on test tasks unless stated. Accuracy = exact number recalled.\n",
    ]
    if test:
        sections += [
            "## Main results\n", main_table(test),
            "## Accuracy by needle depth\n", breakdown_table(test, "depth", "depth"),
            "## Accuracy by document length (tokens)\n", breakdown_table(test, "length", "len"),
            "## Question before the document as well as after\n", breakdown_table(test, "question_first", "q first:"),
            "## Ablations (paired McNemar tests)\n", comparison_table(test, ablation_pairs(test)),
            "## Errors by category\n", error_table(test),
        ]  # fmt: skip
        chart_accuracy_vs_memory(test, out / "accuracy_vs_memory.png")
        chart_accuracy_by_depth(test, out / "accuracy_by_depth.png")
        sections.append(
            "![Accuracy against memory](accuracy_vs_memory.png)\n\n![Accuracy by depth](accuracy_by_depth.png)\n"
        )
    sections += ["## Tuning (validation tasks)\n", tuning_table(out)]
    real = load_stage(out, "real_text")
    if real:
        sections += [
            "## Real-text haystack (WikiText-103)\n",
            main_table(real),
            error_table(real),
        ]
    ppl = read_rows(out / "runs" / "perplexity.jsonl")
    if ppl:
        sections += ["## Perplexity on text read in chunks\n", perplexity_table(ppl)]
    sections += ["## vLLM reference (same model and GPU)\n", vllm_section(out)]
    markdown = "\n".join(sections)
    (out / "results.md").write_text(markdown, encoding="utf-8")
    return markdown


def write_error_sheet(out: Path) -> Path:
    """Every wrong test answer in one CSV, with an empty column for a hand-checked category."""
    import csv

    rows = [r for rows in load_stage(out, "test").values() for r in rows if r["error"]]
    path = out / "errors.csv"
    fields = [
        "method",
        "task_id",
        "kind",
        "length",
        "depth",
        "question_first",
        "expected",
        "reply",
        "needle_kept",
        "error",
        "checked_category",
        "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**r, "checked_category": "", "note": ""} for r in rows)
    return path


def main() -> None:
    """Build the report of one run folder."""
    parser = argparse.ArgumentParser(description="Build results tables and charts.")
    parser.add_argument("--name", default="main", help="run folder inside artifacts/")
    parser.add_argument("--errors", action="store_true", help="also write errors.csv for hand review")
    args = parser.parse_args()
    out = Path("artifacts") / args.name
    print(build_report(out))
    if args.errors:
        print(f"wrote {write_error_sheet(out)}")


if __name__ == "__main__":
    main()

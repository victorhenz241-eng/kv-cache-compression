"""Data access for the website.

Everything here reads the saved run (``artifacts/main``, or the folder in ``KVC_RESULTS``)
and the work log. Nothing is written and no result is typed by hand: the site recomputes
every number with the same functions as the report.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from models.utils import ModelShape
from src.evaluation import accuracy_by, mcnemar_p_value, paired, summarise
from src.reporting import load_stage
from src.training import read_rows

PROJECT = Path(__file__).resolve().parent.parent
LOG = PROJECT / "docs" / "LOG.md"
REPORT = PROJECT / "report.pdf"

TITLE = "How much can a language model forget and still answer?"
SUBTITLE = "Compressing the KV cache of Qwen2.5-0.5B: eviction, quantization and vLLM"
TEAM = ("Victor Henz",)
COURSE = "Natural Language Processing · Final project (option 11) · ESSEC & CentraleSupélec"
REPOSITORY = "https://github.com/victorhenz241-eng/kv-cache-compression"

QWEN = ModelShape(n_layers=24, n_heads=14, n_kv_heads=2, head_dim=64)
LLAMA_8B = ModelShape(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128)

FAMILY = {
    "full": "Full cache",
    "window": "Sliding window",
    "heavy_hitter": "Heavy hitters",
    "snapkv": "SnapKV",
    "quantized": "Quantized",
    "no_cache": "No cache",
}


def short_name(spec: dict) -> str:
    """Readable method name: "Window 25%", "H2O 25%, no sinks", "4-bit, keys per channel"."""
    kind, budget = spec["kind"], f"{spec.get('budget', 1):.0%}"
    if kind in ("full", "no_cache"):
        return FAMILY[kind]
    if kind in ("window", "heavy_hitter"):
        name = ("Window " if kind == "window" else "H2O ") + budget
        return name + (", no sinks" if spec.get("n_sink") == 0 else "")
    if kind == "snapkv":
        return f"SnapKV {budget}"
    name = f"{spec['bits']}-bit"
    if spec.get("key_axis") == "channel":
        name += ", keys per channel"
    return name + (", no exact tail" if spec.get("residual") == 0 else "")


def display_name(method: str) -> str:
    """Readable name for a method string as saved in the result files ("int4 g32 r0" -> "4-bit, no exact tail")."""
    for rows in run()["test"].values():
        if rows[0].get("method") == method:
            return short_name(rows[0]["spec"])
    return method


def is_ablation(spec: dict) -> bool:
    """Variants that switch one idea off (no sinks, no exact recent tokens)."""
    return spec.get("n_sink") == 0 and spec["kind"] in ("window", "heavy_hitter") or spec.get("residual") == 0


@st.cache_data(show_spinner="Reading the saved results...")
def _load(results: str, version: float) -> dict:
    del version  # part of the cache key only: a new run changes the folder's time stamp
    out = Path(results)
    tuning = out / "tuning.json"
    return {
        "test": load_stage(out, "test"),
        "real_text": load_stage(out, "real_text"),
        "perplexity": read_rows(out / "runs" / "perplexity.jsonl"),
        "vllm": [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("vllm_results*.json"))],
        "tuning": json.loads(tuning.read_text(encoding="utf-8")) if tuning.exists() else {},
    }


def results_dir() -> Path:
    """Folder of the saved run: ``KVC_RESULTS``, else ``artifacts/main``."""
    return Path(os.environ.get("KVC_RESULTS", PROJECT / "artifacts" / "main"))


def run() -> dict:
    """The saved run, read once per change."""
    folder = results_dir()
    stamp = max((p.stat().st_mtime for p in folder.glob("runs/*/*.jsonl")), default=0.0)
    return _load(str(folder), stamp)


def available() -> bool:
    """Whether a test stage has been run."""
    return bool(run()["test"])


def summary(stage: str = "test") -> pd.DataFrame:
    """One row per method: accuracy with its interval, memory, speed and the McNemar p-value vs full."""
    methods = run()[stage]
    reference = methods.get("full", [])
    records = []
    for label, rows in methods.items():
        spec = rows[0]["spec"]
        s = summarise(rows, lambda r: r["full_cache_bytes"])
        records.append(
            {
                "label": label,
                "name": short_name(spec),
                "family": FAMILY[spec["kind"]],
                "kind": spec["kind"],
                "budget": spec.get("budget", 1.0),
                "ablation": is_ablation(spec),
                "n": s["n_tasks"],
                "accuracy": 100 * s["accuracy"],
                "low": 100 * s["accuracy_ci95"][0],
                "high": 100 * s["accuracy_ci95"][1],
                "peak": 100 * s["memory_vs_full"],
                "answering": 100 * s["answering_vs_full"],
                "ms": s["ms_per_token"],
                "ttft": s["ttft_s"],
                "kept": 100 * s["needle_kept"],
                "p": mcnemar_p_value(*paired(rows, reference)) if reference and label != "full" else float("nan"),
            }
        )
    return pd.DataFrame.from_records(records).set_index("label") if records else pd.DataFrame()


def find(stage: str = "test", **wanted) -> str | None:
    """Label of the first method whose spec matches ``wanted`` (missing keys count as defaults)."""
    defaults = {"key_axis": "token", "n_sink": 4, "residual": 32, "budget": 1.0}
    asks_ablation = "n_sink" in wanted or "residual" in wanted
    # "4-bit" means the plain per-token method unless per-channel keys are asked for explicitly.
    wanted = {"key_axis": "token", **wanted} if wanted.get("kind") == "quantized" else wanted
    for label, rows in run()[stage].items():
        spec = rows[0]["spec"]
        if is_ablation(spec) and not asks_ablation:
            continue  # "the 25% window" means the full method, not its no-sinks ablation
        if all(spec.get(k, defaults.get(k)) == v for k, v in wanted.items()):
            return label
    return None


def value(label: str | None, column: str, stage: str = "test") -> float | None:
    """One number of the summary, or None when that method has not run yet."""
    table = summary(stage)
    return None if label is None or label not in table.index else float(table.loc[label, column])


def p_between(a: str, b: str) -> float:
    """Paired McNemar p-value between two methods on the same tasks."""
    methods = run()["test"]
    return mcnemar_p_value(*paired(methods[a], methods[b]))


def by(label: str, key: str) -> dict:
    """Accuracy of one method by depth, length or question position."""
    return accuracy_by(run()["test"][label], key)


def reviewed() -> pd.DataFrame:
    """The sample of wrong answers whose automatic category was checked one by one (empty if none)."""
    path = results_dir() / "errors_reviewed.csv"
    return pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame()


def decisions() -> list[tuple[str, str, str, str]]:
    """(run title, number, decision, reason) for every row of the work log's tables."""
    rows, current = [], ""
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:]
        match = re.match(r"\|\s*(\d+)\s*\|(.*)\|(.*)\|\s*$", line)
        if match:
            rows.append((current, match[1], match[2].strip(), match[3].strip()))
    return rows


def pct(x: float | None, digits: int = 1) -> str:
    """A percentage, or a dash for a method that has not run."""
    return "—" if x is None else f"{x:.{digits}f}%"


def p_text(p: float) -> str:
    """A p-value as words a reader can use."""
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.2g}"

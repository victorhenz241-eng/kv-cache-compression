"""The report builder on a real (tiny) run: tables, charts, ablations, vLLM section, error sheet."""

import csv
import json

import pytest
import yaml

from src.reporting import ablation_pairs, build_report, load_stage, write_error_sheet
from src.training import ExperimentConfig, run
from tests.test_training import CONFIG


@pytest.fixture(scope="module")
def finished_run(tiny, tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    test_methods = CONFIG["test"] + [
        {"kind": "window", "budget": 0.5},
        {"kind": "heavy_hitter", "budget": 0.25},
        {"kind": "window", "budget": 0.25},
        {"kind": "window", "budget": 0.25, "n_sink": 0},
        {"kind": "quantized", "bits": 8, "group_size": 16},
        {"kind": "quantized", "bits": 4, "group_size": 16, "residual": 0},
        {"kind": "quantized", "bits": 4, "group_size": 16},
        {"kind": "quantized", "bits": 4, "group_size": 16, "key_axis": "channel"},
        {"kind": "snapkv", "budget": 0.25, "window": 8},
    ]
    path = root / "c.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, "test": test_methods, "output_dir": str(root / "artifacts")}))
    config = ExperimentConfig.from_yaml(path)
    model, tokenizer = tiny
    run(config, model=model, tokenizer=tokenizer)
    return config.output_dir


def test_report_has_every_section_and_writes_both_charts(finished_run):
    markdown = build_report(finished_run)
    for heading in (
        "Main results",
        "needle depth",
        "document length",
        "Ablations",
        "Errors by category",
        "Tuning",
        "Perplexity",
        "vLLM",
    ):
        assert heading in markdown
    assert (finished_run / "accuracy_vs_memory.png").stat().st_size > 10_000
    assert (finished_run / "accuracy_by_depth.png").stat().st_size > 10_000
    assert "Not run yet" in markdown


def test_ablations_pair_the_right_methods(finished_run):
    names = {(name, a, b) for name, a, b in ablation_pairs(load_stage(finished_run, "test"))}
    labels = {name for name, _, _ in names}
    assert {
        "attention vs recency at 25.0%",
        "attention sinks (window)",
        "8 vs 4 bits",
        "exact recent tokens (int4)",
        "keys per channel vs per token (int4)",
        "question-aware vs streaming eviction at 25.0%",
    } <= labels
    assert ("attention sinks (window)", "window 25% sink4", "window 25% sink0") in names


def test_vllm_results_are_compared_with_our_full_cache(finished_run):
    task_ids = [r["task_id"] for r in load_stage(finished_run, "test")["full"]]
    result = {"kv_cache_dtype": "auto", "gpu": "Tesla T4", "accuracy": 0.5, "throughput_tokens_per_s": 900.0,
              "ttft_s_median": 0.05, "ms_per_token_median": 12.0, "per_task": {t: True for t in task_ids}}  # fmt: skip
    (finished_run / "vllm_results_auto.json").write_text(json.dumps(result))
    markdown = build_report(finished_run)
    assert "| auto | Tesla T4 | 50.0% |" in markdown
    (finished_run / "vllm_results_auto.json").unlink()


def test_error_sheet_lists_every_wrong_answer_with_an_empty_review_column(finished_run):
    path = write_error_sheet(finished_run)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    wrong = sum(1 for rows_ in load_stage(finished_run, "test").values() for r in rows_ if r["error"])
    assert len(rows) == wrong > 0
    assert all(r["checked_category"] == "" and r["error"] for r in rows)

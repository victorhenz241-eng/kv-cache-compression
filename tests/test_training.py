"""The experiment runner on the tiny random model: stages, tuning, resume."""

from pathlib import Path

import yaml

from src.methods import MethodSpec
from src.training import (
    ExperimentConfig,
    choose,
    grid_specs,
    method_from,
    read_rows,
    run,
    select,
)

CONFIG = {
    "name": "tiny", "model": "tiny-random", "seed": 1, "chunk_size": 32, "max_new_tokens": 3,
    "tasks": {"kinds": ["passkey", "multikey"], "lengths": [80, 120], "depths": [0.5], "question_first": [False],
              "validation_per_cell": 1, "test_per_cell": 1},
    "tuning": [{"kind": "heavy_hitter", "budget": 0.5, "grid": {"recent_fraction": [0.25, 0.75]}}],
    "test": [{"kind": "full"}, {"kind": "heavy_hitter", "budget": 0.5}, {"kind": "no_cache", "lengths": [80], "max_tasks": 1},
             {"kind": "quantized", "bits": 4, "group_size": 16}],
    "perplexity": {"n_texts": 1, "tokens": 64, "chunk_size": 16, "methods": [{"kind": "full"}, {"kind": "window", "budget": 0.5}]},
}  # fmt: skip


def _config(tmp_path: Path) -> ExperimentConfig:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, "output_dir": str(tmp_path / "artifacts")}))
    return ExperimentConfig.from_yaml(path)


def test_tuning_grid_and_choice_prefer_the_first_of_equal_scores():
    entry = CONFIG["tuning"][0]
    specs = grid_specs(entry)
    assert [s.recent_fraction for s in specs] == [0.25, 0.75]
    assert choose(entry, {specs[0].label: 0.5, specs[1].label: 0.5}) == {"recent_fraction": 0.25}
    assert choose(entry, {specs[0].label: 0.4, specs[1].label: 0.6}) == {"recent_fraction": 0.75}


def test_test_methods_take_tuned_settings_unless_they_set_their_own():
    tuned = {"heavy_hitter": {"recent_fraction": 0.75}}
    spec, filters = method_from({"kind": "heavy_hitter", "budget": 0.25}, tuned)
    assert spec == MethodSpec("heavy_hitter", budget=0.25, recent_fraction=0.75) and filters == {}
    spec, filters = method_from({"kind": "heavy_hitter", "recent_fraction": 0.5, "max_tasks": 3}, tuned)
    assert spec.recent_fraction == 0.5 and filters == {"max_tasks": 3}


def test_every_stage_runs_end_to_end_and_resumes_without_redoing_work(tiny, tmp_path):
    config = _config(tmp_path)
    model, tokenizer = tiny
    run(config, model=model, tokenizer=tokenizer)
    out = config.output_dir
    assert (out / "tuning.json").exists()
    test_files = sorted(p.name for p in (out / "runs" / "test").glob("*.jsonl"))
    assert len(test_files) == 4
    full_rows = read_rows(out / "runs" / "test" / "full.jsonl")
    assert len(full_rows) == 4 and {
        "correct",
        "error",
        "needle_kept",
        "peak_cache_bytes",
    } <= set(full_rows[0])
    assert full_rows[0]["needle_kept"] == 1.0  # the full cache never evicts the needle
    assert len(read_rows(out / "runs" / "test" / "no-cache.jsonl")) == 1
    assert len(read_rows(out / "runs" / "perplexity.jsonl")) == 2

    stamp = (out / "runs" / "test" / "full.jsonl").stat().st_mtime_ns
    run(config, stages=["test"], model=model, tokenizer=tokenizer)
    assert len(read_rows(out / "runs" / "test" / "full.jsonl")) == 4
    assert (out / "runs" / "test" / "full.jsonl").stat().st_mtime_ns == stamp


def test_real_text_stage_is_skipped_with_a_message_when_data_is_missing(tiny, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_dict = {
        **CONFIG,
        "real_text": {**CONFIG["tasks"], "per_cell": 1, "methods": [{"kind": "full"}]},
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**config_dict, "output_dir": str(tmp_path / "artifacts")}))
    model, tokenizer = tiny
    run(
        ExperimentConfig.from_yaml(path),
        stages=["real_text"],
        model=model,
        tokenizer=tokenizer,
    )
    assert "real_text skipped" in capsys.readouterr().out


def test_filters_keep_only_the_requested_lengths_and_count(tiny):
    from src.preprocessing import make_tasks

    tasks = make_tasks("test", tiny[1], [80, 120], [0.5], [False], 2)
    assert {t.target_tokens for t in select(tasks, {"lengths": [80]})} == {80}
    assert len(select(tasks, {"max_tasks": 3})) == 3


def test_shipped_configs_parse():
    for name in ("config", "quick", "baseline"):
        config = ExperimentConfig.from_yaml(Path(f"configs/{name}.yaml"))
        assert config.test_methods and config.model.startswith("Qwen/")
        for entry in config.test_methods:
            method_from(entry, {})

"""Run the experiments: tune on validation tasks, then measure on test tasks.

There is no neural-network training in this project: the model's weights
never change. What is "trained" are the settings of each cache method
(window split, sink count, group size), chosen on validation tasks only.
The test tasks are used once, for the final numbers.

Stages (each one resumes where it stopped, so a closed laptop or a lost GPU
session costs nothing):

1. ``tune``: every setting in the tuning grid, on validation tasks.
2. ``test``: every test method, with the tuned settings, on test tasks.
3. ``real_text``: a few methods on tasks whose haystack is real Wikipedia text.
4. ``perplexity``: how well each method predicts real text read in chunks.

Results are JSON lines in ``artifacts/<name>/``; ``src/reporting.py`` turns
them into tables and charts.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import yaml

from src.engine import Engine, perplexity
from src.evaluation import error_category, is_correct
from src.inference import answer_task, load_model
from src.methods import MethodSpec
from src.preprocessing import Task, make_tasks, synthetic_sentences, wikitext_sentences

STAGES = ("tune", "test", "real_text", "perplexity")


@dataclass(frozen=True)
class TaskGrid:
    """Which tasks to generate."""

    kinds: tuple[str, ...]
    lengths: tuple[int, ...]
    depths: tuple[float, ...]
    question_first: tuple[bool, ...]
    per_cell: int
    haystack: str = "synthetic"

    @staticmethod
    def parse(raw: dict, per_cell_key: str = "per_cell") -> TaskGrid:
        """Read a task grid from a config section."""
        return TaskGrid(
            tuple(raw["kinds"]), tuple(raw["lengths"]), tuple(float(d) for d in raw["depths"]),
            tuple(bool(q) for q in raw["question_first"]), int(raw[per_cell_key]), raw.get("haystack", "synthetic"),
        )  # fmt: skip

    def build(self, split: str, tokenizer) -> list[Task]:
        """Generate the tasks (same config, same tasks)."""
        return make_tasks(
            split,
            tokenizer,
            self.lengths,
            self.depths,
            self.question_first,
            self.per_cell,
            self.kinds,
            self.haystack,
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything that defines one experiment, parsed once from YAML."""

    name: str
    model: str
    seed: int
    chunk_size: int
    max_new_tokens: int
    output_dir: Path
    validation: TaskGrid
    test: TaskGrid
    tuning: tuple[dict, ...]
    test_methods: tuple[dict, ...]
    real_text: dict = field(default_factory=dict)
    perplexity: dict = field(default_factory=dict)

    @staticmethod
    def from_yaml(path: Path) -> ExperimentConfig:
        """Read and validate a config file; a missing key fails here, not mid-run."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return ExperimentConfig(
            name=raw["name"],
            model=raw["model"],
            seed=int(raw["seed"]),
            chunk_size=int(raw["chunk_size"]),
            max_new_tokens=int(raw["max_new_tokens"]),
            output_dir=Path(raw.get("output_dir", "artifacts")) / raw["name"],
            validation=TaskGrid.parse(raw["tasks"], "validation_per_cell"),
            test=TaskGrid.parse(raw["tasks"], "test_per_cell"),
            tuning=tuple(raw.get("tuning", [])),
            test_methods=tuple(raw["test"]),
            real_text=dict(raw.get("real_text") or {}),
            perplexity=dict(raw.get("perplexity") or {}),
        )


def slug(text: str) -> str:
    """File-name-safe version of a method label."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def read_rows(path: Path) -> list[dict]:
    """Rows of a JSON-lines file, or nothing if it does not exist yet."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def result_row(task: Task, spec: MethodSpec, engine: Engine, answer) -> dict:
    """Everything worth keeping about one answered task."""
    generation = answer.generation
    kept = answer.needle_kept()
    bytes_per_value = torch.finfo(engine.dtype).bits // 8
    full = engine.shape.full_cache_bytes(answer.prompt_tokens + len(generation.token_ids), bytes_per_value)
    return {
        "task_id": task.task_id, "kind": task.kind, "length": task.target_tokens, "depth": task.depth,
        "question_first": task.question_first, "haystack": task.haystack, "method": spec.label,
        "spec": spec.as_dict(), "expected": task.answer, "reply": answer.text, "number": answer.number,
        "correct": is_correct(task.answer, answer.number),
        "error": error_category(task.answer, answer.number, task.distractors, kept),
        "needle_kept": kept, "prompt_tokens": answer.prompt_tokens, "ttft_s": generation.ttft_s,
        "seconds_per_token": generation.seconds_per_token, "peak_cache_bytes": generation.peak_cache_bytes,
        "final_cache_bytes": generation.final_cache_bytes, "full_cache_bytes": full,
    }  # fmt: skip


def run_method(
    engine: Engine,
    tokenizer,
    tasks: Sequence[Task],
    spec: MethodSpec,
    out: Path,
    config: ExperimentConfig,
) -> list[dict]:
    """Answer every task with one method, skipping tasks already in ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(out)
    done = {r["task_id"] for r in rows}
    todo = [t for t in tasks if t.task_id not in done]
    with out.open("a", encoding="utf-8") as handle:
        for i, task in enumerate(todo, start=1):
            answer = answer_task(engine, tokenizer, task, spec, config.max_new_tokens, config.chunk_size)
            row = result_row(task, spec, engine, answer)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            rows.append(row)
            if i % 10 == 0 or i == len(todo):
                print(f"  {spec.label}: {len(done) + i}/{len(tasks)}", flush=True)
    return rows


def grid_specs(entry: dict) -> list[MethodSpec]:
    """Every setting a tuning entry asks to try, in config order."""
    fixed = {k: v for k, v in entry.items() if k != "grid"}
    names = list(entry["grid"])
    return [
        MethodSpec(**fixed, **dict(zip(names, values, strict=True)))
        for values in itertools.product(*entry["grid"].values())
    ]


def choose(entry: dict, scores: dict[str, float]) -> dict[str, Any]:
    """The grid values of the most accurate setting; ties go to the first one tried."""
    best = max(grid_specs(entry), key=lambda spec: scores[spec.label])  # max keeps the first of equals
    return {name: getattr(best, name) for name in entry["grid"]}


def tune(engine: Engine, tokenizer, config: ExperimentConfig) -> dict[str, dict]:
    """Stage 1: pick each method's settings on validation tasks. Returns ``{kind: settings}``."""
    tasks = config.validation.build("validation", tokenizer)
    tuned, report = {}, []
    for entry in config.tuning:
        scores = {}
        for spec in grid_specs(entry):
            rows = run_method(
                engine,
                tokenizer,
                tasks,
                spec,
                config.output_dir / "runs" / "validation" / f"{slug(spec.label)}.jsonl",
                config,
            )
            scores[spec.label] = mean(float(r["correct"]) for r in rows)
        tuned[entry["kind"]] = choose(entry, scores)
        report.append({"kind": entry["kind"], "scores": scores, "chosen": tuned[entry["kind"]]})
    (config.output_dir / "tuning.json").write_text(
        json.dumps({"tuned": tuned, "details": report}, indent=2), encoding="utf-8"
    )
    return tuned


def load_tuned(config: ExperimentConfig) -> dict[str, dict]:
    """Settings chosen by a finished tuning stage (empty if there was none)."""
    path = config.output_dir / "tuning.json"
    return json.loads(path.read_text(encoding="utf-8"))["tuned"] if path.exists() else {}


def method_from(entry: dict, tuned: dict[str, dict]) -> tuple[MethodSpec, dict]:
    """A test method: tuned settings of its kind, overridden by what the entry sets itself.

    Returns the spec and the entry's task filters (``lengths``, ``max_tasks``).
    """
    filters = {k: entry[k] for k in ("lengths", "max_tasks") if k in entry}
    fields = {k: v for k, v in entry.items() if k not in filters}
    return MethodSpec(**{**tuned.get(entry["kind"], {}), **fields}), filters


def select(tasks: Sequence[Task], filters: dict) -> list[Task]:
    """Apply a method's task filters."""
    chosen = [t for t in tasks if "lengths" not in filters or t.target_tokens in filters["lengths"]]
    return chosen[: filters.get("max_tasks", len(chosen))]


def run_tasks(
    engine: Engine,
    tokenizer,
    config: ExperimentConfig,
    tasks: Sequence[Task],
    entries: Sequence[dict],
    stage: str,
) -> None:
    """Run every method entry of a stage on its tasks."""
    tuned = load_tuned(config)
    for entry in entries:
        spec, filters = method_from(entry, tuned)
        run_method(
            engine,
            tokenizer,
            select(tasks, filters),
            spec,
            config.output_dir / "runs" / stage / f"{slug(spec.label)}.jsonl",
            config,
        )


def perplexity_texts(tokenizer, n_texts: int, n_tokens: int) -> list[torch.Tensor]:
    """Token ids of ``n_texts`` texts of ``n_tokens`` tokens: WikiText if downloaded, else filler."""
    try:
        sentences, source = wikitext_sentences(), "wikitext"
    except FileNotFoundError:
        sentences, source = synthetic_sentences(20_000, 7), "synthetic"
    ids = tokenizer(" ".join(sentences[:200_000]), add_special_tokens=False)["input_ids"]
    texts = [torch.tensor(ids[i * n_tokens : (i + 1) * n_tokens]) for i in range(n_texts)]
    print(f"perplexity on {source} text", flush=True)
    return [t for t in texts if t.numel() == n_tokens]


def run_perplexity(engine: Engine, tokenizer, config: ExperimentConfig) -> None:
    """Stage 4: perplexity of each method, one row per text, resumable."""
    settings = config.perplexity
    out = config.output_dir / "runs" / "perplexity.jsonl"
    rows = read_rows(out)
    done = {(r["method"], r["text"]) for r in rows}
    texts = perplexity_texts(tokenizer, int(settings["n_texts"]), int(settings["tokens"]))
    tuned = load_tuned(config)
    with out.open("a", encoding="utf-8") as handle:
        for entry in settings["methods"]:
            spec, _ = method_from(entry, tuned)
            for index, ids in enumerate(texts):
                if (spec.label, index) in done:
                    continue
                value = perplexity(
                    engine,
                    ids,
                    spec.cache_factory(engine.shape.n_layers, ids.numel()),
                    int(settings["chunk_size"]),
                )
                handle.write(
                    json.dumps(
                        {
                            "method": spec.label,
                            "spec": spec.as_dict(),
                            "text": index,
                            "perplexity": value,
                        }
                    )
                    + "\n"
                )
                handle.flush()
            print(f"  perplexity {spec.label}: done", flush=True)


def run(config: ExperimentConfig, stages: Sequence[str] = STAGES, model=None, tokenizer=None) -> None:
    """Run the chosen stages in order. ``model``/``tokenizer`` can be passed to skip loading."""
    torch.manual_seed(config.seed)
    if model is None:
        model, tokenizer = load_model(config.model)
    engine = Engine(model)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2), encoding="utf-8")
    if "tune" in stages and config.tuning:
        print("stage tune", flush=True)
        tune(engine, tokenizer, config)
    if "test" in stages:
        print("stage test", flush=True)
        run_tasks(
            engine,
            tokenizer,
            config,
            config.test.build("test", tokenizer),
            config.test_methods,
            "test",
        )
    if "real_text" in stages and config.real_text:
        try:
            grid = TaskGrid.parse({**config.real_text, "haystack": "wikitext"})
            tasks = grid.build("test", tokenizer)
        except FileNotFoundError as error:
            print(f"stage real_text skipped: {error}", flush=True)
        else:
            print("stage real_text", flush=True)
            run_tasks(
                engine,
                tokenizer,
                config,
                tasks,
                config.real_text["methods"],
                "real_text",
            )
    if "perplexity" in stages and config.perplexity:
        print("stage perplexity", flush=True)
        run_perplexity(engine, tokenizer, config)

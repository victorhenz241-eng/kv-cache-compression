"""Behaviour of task generation and prompt building."""

from pathlib import Path

import pytest

from src.preprocessing import (
    build_prompt,
    load_tasks,
    make_task,
    make_tasks,
    prompt_text,
    save_tasks,
    synthetic_sentences,
)

SENTENCES = synthetic_sentences(500, seed=1)


def _task(tiny, **overrides):
    _, tokenizer = tiny
    args = {
        "kind": "passkey",
        "split": "test",
        "target_tokens": 300,
        "depth": 0.5,
        "question_first": False,
        "index": 0,
    }
    args.update(overrides)
    return make_task(sentences=SENTENCES, tokenizer=tokenizer, **args)


def test_same_arguments_give_the_same_task_and_splits_differ(tiny):
    assert _task(tiny) == _task(tiny)
    assert _task(tiny).answer != _task(tiny, split="validation").answer


def test_document_has_about_the_requested_length_and_contains_the_needle(tiny):
    _, tokenizer = tiny
    task = _task(tiny, target_tokens=400)
    n_tokens = len(tokenizer(task.document, add_special_tokens=False)["input_ids"])
    assert 400 <= n_tokens <= 440
    assert task.needle in task.document and task.answer in task.needle
    assert len(task.answer) == 5 and task.answer.isdigit()


@pytest.mark.parametrize("depth", [0.0, 0.5, 1.0])
def test_needle_sits_at_the_requested_depth(tiny, depth):
    task = _task(tiny, depth=depth)
    where = task.document.index(task.needle) / len(task.document)
    assert abs(where - depth) < 0.08


def test_multikey_has_distractors_with_other_numbers(tiny):
    task = _task(tiny, kind="multikey")
    assert len(task.distractors) == 3 and task.answer not in task.distractors
    assert all(d in task.document for d in task.distractors)
    assert task.question.split("for ")[1].rstrip("?") in task.needle


def test_question_first_adds_the_question_before_the_document(tiny):
    first, last = _task(tiny, question_first=True), _task(tiny)
    assert prompt_text(first).startswith("Question:") and prompt_text(last).startswith("Document:")


def test_prompt_needle_span_points_at_the_needle_tokens(tiny):
    _, tokenizer = tiny
    task = _task(tiny)
    ids, (start, end) = build_prompt(task, tokenizer)
    assert tokenizer.decode(ids[start:end]).replace(" ", "") == task.needle.replace(" ", "")


def test_unknown_kind_is_refused(tiny):
    with pytest.raises(ValueError):
        _task(tiny, kind="riddle")


def test_task_grid_and_file_round_trip(tiny, tmp_path: Path):
    _, tokenizer = tiny
    tasks = make_tasks(
        "validation",
        tokenizer,
        lengths=[200],
        depths=[0.0, 1.0],
        question_first=[False, True],
        per_cell=2,
    )
    assert len(tasks) == 2 * 1 * 2 * 2 * 2
    assert len({t.task_id for t in tasks}) == len(tasks)
    save_tasks(tasks, tmp_path / "t.jsonl")
    assert list(load_tasks(tmp_path / "t.jsonl")) == tasks


def test_wikitext_haystack_needs_the_data_step(tiny, tmp_path, monkeypatch):
    _, tokenizer = tiny
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="make data"):
        make_tasks("test", tokenizer, [100], [0.5], [False], 1, haystack="wikitext")

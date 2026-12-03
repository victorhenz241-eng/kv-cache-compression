"""Behaviour of scoring, error categories and significance tests."""

import math

import pytest

from src.evaluation import (
    DIGITS,
    DISTRACTOR,
    NEEDLE_EVICTED,
    NO_NUMBER,
    OTHER,
    accuracy_by,
    bootstrap_interval,
    edit_distance,
    error_category,
    is_correct,
    mcnemar_p_value,
    paired,
    summarise,
)


def test_only_the_exact_number_counts_as_right():
    assert is_correct("48152", "48152")
    assert not is_correct("48152", "4815")
    assert not is_correct("48152", None)


def test_edit_distance_counts_single_character_edits():
    assert edit_distance("48152", "48152") == 0
    assert edit_distance("48152", "48153") == 1
    assert edit_distance("48152", "4815") == 1
    assert edit_distance("12345", "99999") == 5


@pytest.mark.parametrize(
    "number,kept,expected",
    [
        (
            "48152",
            0.0,
            None,
        ),  # right answer: no category even if the needle was evicted
        ("11111", 0.2, NEEDLE_EVICTED),
        (None, 1.0, NO_NUMBER),
        ("70000", 1.0, DISTRACTOR),
        ("48153", 1.0, DIGITS),
        ("99999", 0.9, OTHER),
    ],
)
def test_errors_are_sorted_from_the_most_specific_cause(number, kept, expected):
    assert error_category("48152", number, ("70000",), kept) == expected


def test_bootstrap_interval_brackets_the_mean_and_is_seeded():
    values = [1.0] * 70 + [0.0] * 30
    low, high = bootstrap_interval(values)
    assert low < 0.7 < high and high - low < 0.25
    assert (low, high) == bootstrap_interval(values)
    assert all(math.isnan(v) for v in bootstrap_interval([]))


def test_mcnemar_detects_only_a_one_sided_difference():
    assert mcnemar_p_value([True, False], [True, False]) == 1.0
    assert mcnemar_p_value([True] * 12, [False] * 12) < 0.001
    assert mcnemar_p_value([True, False] * 6, [False, True] * 6) == 1.0


def _row(task_id, correct, depth=0.5, peak=50):
    return {"task_id": task_id, "correct": correct, "depth": depth, "peak_cache_bytes": peak, "prompt_tokens": 10,
            "needle_kept": 1.0, "ttft_s": 0.5, "seconds_per_token": 0.01}  # fmt: skip


def test_summary_reports_accuracy_memory_share_and_speed():
    rows = [_row("a", True, peak=50), _row("b", False, peak=30)]
    summary = summarise(rows, full_bytes=lambda r: 100)
    assert summary["accuracy"] == 0.5 and summary["memory_vs_full"] == pytest.approx(0.4)
    assert summary["ms_per_token"] == pytest.approx(10.0) and summary["n_tasks"] == 2


def test_accuracy_by_groups_and_pairing_matches_task_ids():
    rows = [_row("a", True, 0.1), _row("b", False, 0.1), _row("c", True, 0.9)]
    assert accuracy_by(rows, "depth") == {0.1: 0.5, 0.9: 1.0}
    a, b = paired(rows, [_row("c", False), _row("a", True)])
    assert (a, b) == ([True, True], [True, False])

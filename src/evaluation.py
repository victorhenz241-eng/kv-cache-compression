"""Score answers, sort errors into causes, and test whether differences are real.

Everything here is a pure function of result rows (one row = one task
answered by one method), so it can be tested without a model.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import mean

import numpy as np

NEEDLE_EVICTED = "needle evicted"
NO_NUMBER = "no number in the answer"
DISTRACTOR = "gave a distractor's number"
DIGITS = "digits corrupted"
OTHER = "needle kept, wrong answer"
ERROR_CATEGORIES = (NEEDLE_EVICTED, NO_NUMBER, DISTRACTOR, DIGITS, OTHER)


def is_correct(answer: str, number: str | None) -> bool:
    """Right only if the first number in the reply is exactly the expected one."""
    return number == answer


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: fewest single-character edits turning ``a`` into ``b``."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def error_category(answer: str, number: str | None, distractors: Sequence[str], needle_kept: float) -> str | None:
    """Why an answer is wrong, from the most to the least specific cause; None if it is right.

    The order matters: if most of the needle was evicted, that is the cause
    whatever the model then said.
    """
    if is_correct(answer, number):
        return None
    if needle_kept < 0.5:
        return NEEDLE_EVICTED
    if number is None:
        return NO_NUMBER
    if number in distractors:
        return DISTRACTOR
    if edit_distance(number, answer) <= 2:
        return DIGITS
    return OTHER


def bootstrap_interval(values: Sequence[float], n_resamples: int = 2000, seed: int = 13) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean of ``values``."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, (n_resamples, data.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def mcnemar_p_value(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired right/wrong outcomes.

    Only tasks where exactly one method is right carry information; under
    "no difference" each such task favours either method with probability 1/2.
    """
    only_a = sum(a and not b for a, b in zip(correct_a, correct_b, strict=True))
    only_b = sum(b and not a for a, b in zip(correct_a, correct_b, strict=True))
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(only_a, only_b) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def summarise(rows: Sequence[dict], full_bytes: Callable[[dict], int]) -> dict:
    """Headline numbers of one method on one set of tasks.

    Args:
        rows: result rows of one method.
        full_bytes: size an uncompressed cache would have for a row's prompt,
            used to report memory as a fraction of the full cache.
    """
    correct = [float(r["correct"]) for r in rows]
    low, high = bootstrap_interval(correct)
    return {
        "n_tasks": len(rows),
        "accuracy": mean(correct),
        "accuracy_ci95": [low, high],
        "memory_vs_full": mean(r["peak_cache_bytes"] / full_bytes(r) for r in rows),
        "peak_cache_mb": mean(r["peak_cache_bytes"] for r in rows) / 2**20,
        # memory left once the prompt is read; older result files lack it, so fall back to the peak
        "answering_vs_full": mean(r.get("final_cache_bytes", r["peak_cache_bytes"]) / full_bytes(r) for r in rows),
        "needle_kept": mean(r["needle_kept"] for r in rows),
        "ttft_s": mean(r["ttft_s"] for r in rows),
        "ms_per_token": 1000 * mean(r["seconds_per_token"] for r in rows),
    }


def accuracy_by(rows: Sequence[dict], key: str) -> dict:
    """Accuracy for each value of ``key`` (for example needle depth or length)."""
    groups: dict = {}
    for row in rows:
        groups.setdefault(row[key], []).append(float(row["correct"]))
    return {value: mean(scores) for value, scores in sorted(groups.items())}


def paired(rows_a: Sequence[dict], rows_b: Sequence[dict]) -> tuple[list[bool], list[bool]]:
    """Right/wrong of two methods on the tasks both have answered, in the same order."""
    by_id_b = {r["task_id"]: r["correct"] for r in rows_b}
    shared = [r for r in rows_a if r["task_id"] in by_id_b]
    return [r["correct"] for r in shared], [by_id_b[r["task_id"]] for r in shared]

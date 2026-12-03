"""Build the long-document questions the caches are tested on.

Every task is a long text (the "haystack") with one important sentence (the
"needle") hidden at a chosen depth, and a question that can only be answered
from the needle. This is the needle-in-a-haystack setup of RULER (Hsieh et
al., 2024) and of passkey retrieval (Mohtashami and Jaggi, 2023). Its
advantage here: we know exactly where the answer is, so when a compressed
cache fails we can check whether it threw the needle away.

Two kinds of task:

* ``passkey``: one number to recall.
* ``multikey``: several similar sentences ("the magic number for X is N"),
  only one of which is asked about. The others are distractors.

Two kinds of haystack: generated filler sentences (default, no download) and
real Wikipedia text from WikiText-103 (``make data``).

Everything is generated from a seed, so the same seed gives the same tasks.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

PROCESSED = Path("data/processed")
KINDS = ("passkey", "multikey")
SPLIT_SEEDS = {"validation": 1001, "test": 2002}

_SUBJECTS = (
    "The old river",
    "A quiet village",
    "The morning train",
    "Our neighbour",
    "The small museum",
    "A tired farmer",
    "The city library",
    "The mountain road",
    "A young painter",
    "The harbour market",
)
_VERBS = (
    "carries",
    "remembers",
    "welcomes",
    "hides",
    "follows",
    "watches",
    "collects",
    "describes",
    "keeps",
    "shows",
)
_OBJECTS = (
    "stories from the past",
    "visitors every summer",
    "the colours of autumn",
    "letters nobody reads",
    "the sound of the rain",
    "maps of forgotten places",
    "the first light of day",
    "boxes of old photographs",
    "the names of the streets",
    "songs about the sea",
)
_ENDINGS = (
    "without hurry.",
    "every single year.",
    "as it always has.",
    "when the wind changes.",
    "long after dark.",
    "with great care.",
    "near the bridge.",
    "in the early spring.",
    "for anyone who asks.",
    "before the festival.",
)
KEY_WORDS = ("apple", "harbour", "violin", "glacier", "lantern", "meadow", "compass", "falcon", "orchard", "ribbon",
             "canyon", "pepper", "saddle", "thimble", "walnut", "beacon", "cobalt", "dune", "ember", "fjord")  # fmt: skip


class Tokenizer(Protocol):
    """The part of a Hugging Face tokenizer this module uses."""

    def __call__(self, text: str, **kwargs):
        """Tokenize ``text``; the result has an ``input_ids`` entry."""
        ...


@dataclass(frozen=True)
class Task:
    """One question about one long document.

    Attributes:
        task_id: unique and stable id, e.g. ``test-passkey-2000-0.50-qlast-3``.
        split: ``validation`` (for tuning) or ``test`` (for final numbers).
        kind: ``passkey`` or ``multikey``.
        target_tokens: requested document length in tokens.
        depth: where the needle sits, 0.0 = start, 1.0 = end.
        question_first: the question also appears before the document.
        haystack: ``synthetic`` or ``wikitext``.
        document: the full text with the needle(s).
        question: what is asked.
        answer: the expected number, as text.
        needle: the sentence that contains the answer.
        distractors: numbers of the other needles (multikey only).
    """

    task_id: str
    split: str
    kind: str
    target_tokens: int
    depth: float
    question_first: bool
    haystack: str
    document: str
    question: str
    answer: str
    needle: str
    distractors: tuple[str, ...] = ()


def synthetic_sentences(n: int, seed: int) -> list[str]:
    """Plausible but meaningless filler sentences."""
    rng = random.Random(seed)
    return [
        f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} {rng.choice(_ENDINGS)}" for _ in range(n)
    ]


def wikitext_sentences(path: Path = PROCESSED / "wikitext_sentences.txt") -> list[str]:
    """Real sentences prepared by ``data/scripts/download.py``."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `make data` first")
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def vocabulary_text() -> str:
    """Every word the generated tasks can contain (used to build the tiny test tokenizer)."""
    words = " ".join(_SUBJECTS + _VERBS + _OBJECTS + _ENDINGS + KEY_WORDS)
    return (
        words
        + " The pass key is Remember it special magic number for What Question Document Answer with only . ? : 0 1 2 3 4 5 6 7 8 9"
    )


def _number(rng: random.Random, digits: int = 5) -> str:
    return str(rng.randint(10 ** (digits - 1), 10**digits - 1))


def _needles(kind: str, rng: random.Random, n_distractors: int) -> tuple[str, str, str, list[str], tuple[str, ...]]:
    """Return (needle, question, answer, distractor sentences, distractor answers)."""
    if kind == "passkey":
        value = _number(rng)
        return (
            f"The pass key is {value}. Remember it.",
            "What is the pass key?",
            value,
            [],
            (),
        )
    if kind == "multikey":
        keys = rng.sample(KEY_WORDS, n_distractors + 1)
        values = [_number(rng) for _ in keys]
        sentences = [f"The special magic number for {k} is {v}." for k, v in zip(keys, values, strict=True)]
        question = f"What is the special magic number for {keys[0]}?"
        return sentences[0], question, values[0], sentences[1:], tuple(values[1:])
    raise ValueError(f"unknown task kind: {kind!r}")


def _fill(sentences: Sequence[str], rng: random.Random, target_tokens: int, count_tokens) -> list[str]:
    """Pick filler sentences until the text reaches about ``target_tokens`` tokens."""
    chosen, total = [], 0
    start = rng.randrange(len(sentences))
    while total < target_tokens:
        sentence = sentences[(start + len(chosen)) % len(sentences)]
        chosen.append(sentence)
        total += count_tokens(" " + sentence)
    return chosen


def make_task(
    kind: str,
    split: str,
    target_tokens: int,
    depth: float,
    question_first: bool,
    index: int,
    sentences: Sequence[str],
    tokenizer: Tokenizer,
    haystack: str = "synthetic",
    n_distractors: int = 3,
) -> Task:
    """Build one task. Same arguments, same task."""
    task_id = f"{split}-{kind}-{haystack}-{target_tokens}-{depth:.2f}-{'qfirst' if question_first else 'qlast'}-{index}"
    rng = random.Random(f"{SPLIT_SEEDS[split]}|{task_id}")
    needle, question, answer, others, distractors = _needles(kind, rng, n_distractors)

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    filler = _fill(sentences, rng, target_tokens - count_tokens(needle), count_tokens)
    for other in others:  # distractors go at random places, away from the needle's slot
        filler.insert(rng.randrange(len(filler) + 1), other)
    filler.insert(round(depth * len(filler)), needle)
    return Task(
        task_id,
        split,
        kind,
        target_tokens,
        depth,
        question_first,
        haystack,
        " ".join(filler),
        question,
        answer,
        needle,
        distractors,
    )


def make_tasks(
    split: str,
    tokenizer: Tokenizer,
    lengths: Sequence[int],
    depths: Sequence[float],
    question_first: Sequence[bool],
    per_cell: int,
    kinds: Sequence[str] = KINDS,
    haystack: str = "synthetic",
) -> list[Task]:
    """Every combination of kind x length x depth x question position, ``per_cell`` times."""
    sentences = synthetic_sentences(5000, SPLIT_SEEDS[split]) if haystack == "synthetic" else wikitext_sentences()
    return [
        make_task(kind, split, length, depth, qf, i, sentences, tokenizer, haystack)
        for kind in kinds
        for length in lengths
        for depth in depths
        for qf in question_first
        for i in range(per_cell)
    ]


def prompt_text(task: Task) -> str:
    """The user message: optional question, document, question, answer instruction."""
    return user_message(task.document, task.question, task.question_first)


def user_message(document: str, question: str, question_first: bool = False, number_only: bool = True) -> str:
    """The single prompt format used everywhere (experiments and demo)."""
    head = f"Question: {question}\n\n" if question_first else ""
    instruction = "\nAnswer with the number only." if number_only else "\nAnswer briefly."
    return f"{head}Document:\n{document}\n\nQuestion: {question}{instruction}"


def encode_message(message: str, tokenizer) -> tuple[str, list[int], list[tuple[int, int]]]:
    """Apply the chat template (if the model has one) and tokenize.

    Returns the full text, its token ids, and each token's character span.
    """
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = message + "\n"
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return (
        text,
        list(encoded["input_ids"]),
        [tuple(span) for span in encoded["offset_mapping"]],
    )


def tokens_in(offsets: list[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    """Token span ``[start, end)`` covering the characters ``[char_start, char_end)``."""
    covered = [i for i, (a, b) in enumerate(offsets) if a < char_end and b > char_start]
    if not covered:
        raise ValueError("no token covers this character span")
    return covered[0], covered[-1] + 1


def build_prompt(task: Task, tokenizer) -> tuple[list[int], tuple[int, int]]:
    """Token ids of the full prompt, and the token span ``[start, end)`` of the needle."""
    text, ids, offsets = encode_message(prompt_text(task), tokenizer)
    char_start = text.index(task.document) + task.document.index(task.needle)
    return ids, tokens_in(offsets, char_start, char_start + len(task.needle))


def save_tasks(tasks: Sequence[Task], path: Path) -> None:
    """Write tasks as JSON lines (overwrites)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks), encoding="utf-8")


def load_tasks(path: Path) -> Iterator[Task]:
    """Read tasks written by :func:`save_tasks`."""
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["distractors"] = tuple(record["distractors"])
        yield Task(**record)

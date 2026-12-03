"""Behaviour of free-form questions (the demo's path), input checks and the data cleaner."""

import pytest

from data.scripts.download import clean_sentences
from src.engine import Engine
from src.inference import MAX_DOCUMENT_CHARS, InputError, ask, first_number
from src.methods import MethodSpec

DOCUMENT = " ".join(["The old river carries stories from the past without hurry."] * 8)


def test_first_number_finds_the_first_run_of_digits():
    assert first_number("The pass key is 48152.") == "48152"
    assert first_number("no digits") is None


def test_full_cache_keeps_every_document_token(tiny):
    model, tokenizer = tiny
    result = ask(
        Engine(model),
        tokenizer,
        DOCUMENT,
        "What does the river carry?",
        MethodSpec("full"),
        max_new_tokens=4,
    )
    assert result.kept_share and all(share == 1.0 for share in result.kept_share)
    assert "".join(result.document_tokens) == DOCUMENT
    assert result.generation.peak_cache_bytes > 0


def test_small_window_drops_the_middle_of_the_document(tiny):
    model, tokenizer = tiny
    result = ask(
        Engine(model),
        tokenizer,
        DOCUMENT,
        "What?",
        MethodSpec("window", budget=0.25, n_sink=4),
        4,
        chunk_size=16,
    )
    shares = result.kept_share
    assert shares[len(shares) // 2] == 0.0 and min(shares) == 0.0
    assert (
        result.generation.peak_cache_bytes
        < ask(Engine(model), tokenizer, DOCUMENT, "What?", MethodSpec("full"), 4).generation.peak_cache_bytes
    )


@pytest.mark.parametrize(
    "document,question",
    [("", "q?"), ("text", "  "), ("x" * (MAX_DOCUMENT_CHARS + 1), "q?")],
)
def test_bad_input_is_refused_with_a_readable_message(tiny, document, question):
    model, tokenizer = tiny
    with pytest.raises(InputError) as error:
        ask(Engine(model), tokenizer, document, question, MethodSpec("full"))
    assert len(str(error.value)) > 20


def test_wikitext_cleaning_removes_headings_and_markup():
    lines = [
        " = Valkyria Chronicles = ",
        "",
        " The game sold 1 @,@ 000 copies in a well @-@ known market . It was popular .",
    ]
    assert clean_sentences(lines, min_chars=10) == [
        "The game sold 1,000 copies in a well-known market.",
        "It was popular.",
    ]

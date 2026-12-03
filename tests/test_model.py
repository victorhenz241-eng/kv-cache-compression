"""The hand-written forward pass and generation match Hugging Face exactly.

These are the tests that make every later number trustworthy: if the engine
with a full cache did not reproduce the reference model, compression results
would mean nothing.
"""

import pytest
import torch

from models.baseline import FullCache
from src.engine import Engine, generate, perplexity, prefill
from src.inference import check_against_reference

PROMPTS = [
    "The old river carries stories from the past without hurry.",
    "The pass key is 4 8 1 5 2 . Remember it. What is the pass key ?",
    "A quiet village welcomes visitors every summer near the bridge. The city library keeps maps of forgotten places.",
]


def test_forward_pass_gives_the_same_logits_as_hugging_face(tiny):
    model, tokenizer = tiny
    for row in check_against_reference(model, tokenizer, PROMPTS, max_new_tokens=12):
        assert row["max_logit_diff"] < 1e-4, row


def test_greedy_generation_is_token_for_token_identical_to_hugging_face(tiny):
    model, tokenizer = tiny
    assert all(row["same_tokens"] for row in check_against_reference(model, tokenizer, PROMPTS, max_new_tokens=12))


def test_reading_the_prompt_in_chunks_changes_nothing(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = torch.tensor(tokenizer(PROMPTS[2], add_special_tokens=False)["input_ids"])
    whole = prefill(engine, ids, FullCache(2), chunk_size=1000)
    pieces = prefill(engine, ids, FullCache(2), chunk_size=3)
    assert torch.allclose(whole, pieces, atol=1e-5)


def test_no_cache_baseline_gives_the_same_tokens_as_the_cache(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = torch.tensor(tokenizer(PROMPTS[0], add_special_tokens=False)["input_ids"])
    with_cache = generate(engine, ids, lambda: FullCache(2), 8)
    without = generate(engine, ids, lambda: FullCache(2), 8, use_cache=False)
    assert with_cache.token_ids == without.token_ids
    assert with_cache.ttft_s > 0 and with_cache.seconds_per_token > 0


def test_full_cache_memory_matches_the_textbook_formula(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = torch.tensor(tokenizer(PROMPTS[2], add_special_tokens=False)["input_ids"])
    cache = FullCache(engine.shape.n_layers)
    prefill(engine, ids, cache, chunk_size=4)
    assert cache.nbytes() == engine.shape.full_cache_bytes(ids.numel(), bytes_per_value=4)
    assert cache.peak_nbytes == cache.nbytes()
    assert cache.kept_positions(0).tolist() == list(range(ids.numel()))


def test_perplexity_is_finite_and_the_same_whatever_the_chunk_size(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = torch.tensor(tokenizer(" ".join(PROMPTS), add_special_tokens=False)["input_ids"])
    small, large = (
        perplexity(engine, ids, lambda: FullCache(2), 4),
        perplexity(engine, ids, lambda: FullCache(2), 64),
    )
    assert 1.0 < small < float(model.config.vocab_size) * 2
    assert small == pytest.approx(large, rel=1e-4)

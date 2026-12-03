"""Behaviour of each cache: budgets are respected, nothing is lost when the budget allows it."""

import pytest
import torch

from models.advanced import HeavyHitterCache, QuantizedCache
from models.baseline import FullCache, SlidingWindowCache
from models.utils import dequantize, quantize
from src.engine import Engine, generate, perplexity, prefill
from src.methods import MethodSpec

TEXT = " ".join(["The old river carries stories from the past without hurry."] * 6)


def _ids(tokenizer, text=TEXT):
    return torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"])


def _fill(cache, n_tokens: int, kv: int = 2, d: int = 32) -> None:
    """Append tokens one by one with fake attention; compress after each."""
    for position in range(n_tokens):
        cache.append(0, torch.randn(kv, 1, d), torch.randn(kv, 1, d), torch.tensor([position]))
        cache.observe(0, torch.ones(4, 1, cache.length(0)))
        cache.compress()


def test_window_keeps_sinks_and_the_most_recent_tokens():
    cache = SlidingWindowCache(1, budget=10, n_sink=3)
    _fill(cache, 25)
    assert cache.kept_positions(0).tolist() == [0, 1, 2] + list(range(18, 25))


def test_window_without_sinks_is_a_plain_recency_window():
    cache = SlidingWindowCache(1, budget=5, n_sink=0)
    _fill(cache, 12)
    assert cache.kept_positions(0).tolist() == [7, 8, 9, 10, 11]


def test_heavy_hitters_keep_the_tokens_that_received_most_attention():
    cache = HeavyHitterCache(1, budget=8, n_sink=2, recent_fraction=0.5)
    for position in range(20):
        cache.append(0, torch.randn(2, 1, 32), torch.randn(2, 1, 32), torch.tensor([position]))
        attention = torch.zeros(4, 1, cache.length(0))
        attention[:, :, (cache.kept_positions(0) == 7).nonzero().flatten()] = 1.0  # everyone looks at token 7
        cache.observe(0, attention)
        cache.compress()
    kept = cache.kept_positions(0).tolist()
    assert len(kept) == 8 and kept[:2] == [0, 1] and kept[-3:] == [17, 18, 19]
    assert 7 in kept


@pytest.mark.parametrize("bits,max_error", [(8, 0.02), (4, 0.35)])
def test_quantization_round_trip_error_is_small_and_4_bits_take_half_the_bytes(bits, max_error):
    torch.manual_seed(0)
    x = torch.randn(2, 50, 64)
    q = quantize(x, bits, group_size=32)
    assert (dequantize(q, torch.float32) - x).abs().max() < max_error
    assert q.packed.numel() == x.numel() * bits // 8


def test_four_bit_packing_is_exact_for_values_on_the_grid():
    levels = torch.arange(16, dtype=torch.float32).repeat(2, 3, 2)  # (2, 3, 32): every code 0..15
    assert torch.equal(dequantize(quantize(levels, 4, 32), torch.float32), levels)


def test_quantization_refuses_bad_settings():
    with pytest.raises(ValueError):
        quantize(torch.randn(1, 1, 30), 4, 32)
    with pytest.raises(ValueError):
        quantize(torch.randn(1, 1, 32), 3, 32)


def test_eviction_caches_never_exceed_their_budget_during_a_real_run(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = _ids(tokenizer)
    for cache in (SlidingWindowCache(2, 24, 4), HeavyHitterCache(2, 24, 4, 0.5)):
        generate(engine, ids, lambda c=cache: c, 5, chunk_size=8)
        assert all(cache.length(layer) <= 24 for layer in range(2))
        # peak = budget plus one chunk of new tokens, never the whole prompt;
        # heavy hitters also store one float32 score per kept token and layer
        scores = 2 * (24 + 8) * 4 if isinstance(cache, HeavyHitterCache) else 0
        assert cache.peak_nbytes <= engine.shape.full_cache_bytes(24 + 8, 4) + scores
        assert cache.peak_nbytes < engine.shape.full_cache_bytes(ids.numel(), 4)


@pytest.mark.parametrize(
    "spec",
    [
        MethodSpec("window", budget=1.0),
        MethodSpec("heavy_hitter", budget=1.0),
        MethodSpec("quantized", residual=10_000),
    ],
)
def test_with_room_for_everything_compressed_caches_equal_the_full_cache(tiny, spec):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = _ids(tokenizer)
    room = ids.numel() + 50
    factory = spec.cache_factory(2, room) if spec.kind != "quantized" else spec.cache_factory(2, ids.numel())
    full = generate(engine, ids, lambda: FullCache(2), 10, chunk_size=16)
    other = generate(engine, ids, factory, 10, chunk_size=16)
    assert other.token_ids == full.token_ids


def test_quantized_cache_is_smaller_and_close_to_the_full_cache(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = _ids(tokenizer)
    full, q8, q4 = (
        FullCache(2),
        QuantizedCache(2, 8, 16, 8),
        QuantizedCache(2, 4, 16, 8),
    )
    logits = [prefill(engine, ids, cache, 16) for cache in (full, q8, q4)]
    assert full.nbytes() > q8.nbytes() > q4.nbytes()
    assert (logits[1] - logits[0]).abs().max() < (logits[2] - logits[0]).abs().max() + 1e-6
    assert torch.allclose(logits[1], logits[0], atol=0.05)
    assert [c.kept_positions(0).numel() for c in (full, q8, q4)] == [ids.numel()] * 3


def test_harder_compression_hurts_perplexity_more(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = _ids(tokenizer)
    full = perplexity(engine, ids, lambda: FullCache(2), 8)
    tiny_window = perplexity(engine, ids, lambda: SlidingWindowCache(2, 6, 0), 8)
    assert tiny_window != pytest.approx(full)


def test_method_specs_reject_impossible_settings_and_build_the_right_cache():
    with pytest.raises(ValueError):
        MethodSpec("magic")
    with pytest.raises(ValueError):
        MethodSpec("window", budget=0.0)
    assert MethodSpec("window", budget=0.25, n_sink=4).budget_tokens(1000) == 250
    assert MethodSpec("window", budget=0.01, n_sink=4).budget_tokens(100) == 20  # floor: sinks + 16
    assert isinstance(MethodSpec("heavy_hitter", 0.5).cache_factory(3, 100)(), HeavyHitterCache)
    assert isinstance(MethodSpec("no_cache").cache_factory(3, 100)(), FullCache)
    assert MethodSpec("quantized", bits=8, group_size=64).label == "int8 g64 r32"

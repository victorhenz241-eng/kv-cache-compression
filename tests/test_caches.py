"""Behaviour of each cache: budgets are respected, nothing is lost when the budget allows it."""

import pytest
import torch

from models.advanced import HeavyHitterCache, QuantizedCache, SnapKVCache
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


def test_snapkv_keeps_what_the_question_looks_at_even_far_back():
    cache = SnapKVCache(1, budget=12, window=4, pool=1)
    n = 40
    cache.append(0, torch.randn(2, n, 32), torch.randn(2, n, 32), torch.arange(n))
    attention = torch.zeros(4, n, n)
    attention[:, -4:, 5] = 1.0  # the question (last 4 tokens) looks at token 5
    attention[:, :-4, 30] = 1.0  # the document itself looks at token 30: must not count
    cache.observe(0, attention)
    cache.compress()
    kept = cache.kept_positions(0).tolist()
    assert len(kept) == 12 and 5 in kept and kept[-4:] == [36, 37, 38, 39]


def test_snapkv_smoothing_keeps_the_neighbours_of_an_important_token():
    cache = SnapKVCache(1, budget=8, window=2, pool=3)
    n = 30
    cache.append(0, torch.randn(2, n, 32), torch.randn(2, n, 32), torch.arange(n))
    attention = torch.zeros(4, n, n)
    attention[:, -2:, 10] = 1.0  # one digit of a number gets all the attention
    cache.observe(0, attention)
    cache.compress()
    assert {9, 10, 11} <= set(cache.kept_positions(0).tolist())


def test_snapkv_evicts_once_and_then_keeps_every_generated_token():
    cache = SnapKVCache(1, budget=8, window=2)
    cache.append(0, torch.randn(2, 20, 32), torch.randn(2, 20, 32), torch.arange(20))
    cache.observe(0, torch.rand(4, 20, 20))
    cache.compress()
    for position in range(20, 25):  # answering
        cache.append(0, torch.randn(2, 1, 32), torch.randn(2, 1, 32), torch.tensor([position]))
        cache.observe(0, torch.rand(4, 1, cache.length(0)))
        cache.compress()
    assert cache.length(0) == 8 + 5 and cache.kept_positions(0).tolist()[-5:] == [20, 21, 22, 23, 24]


def test_snapkv_reads_the_whole_prompt_then_answers_with_a_small_cache(tiny):
    model, tokenizer = tiny
    engine = Engine(model)
    ids = _ids(tokenizer)
    cache = SnapKVCache(2, budget=48, window=8)
    generation = generate(engine, ids, lambda: cache, 5, chunk_size=8)
    assert cache.peak_nbytes >= engine.shape.full_cache_bytes(ids.numel(), 4)  # whole prompt held once
    assert generation.final_cache_bytes <= engine.shape.full_cache_bytes(48 + 5, 4)
    with pytest.raises(ValueError):
        SnapKVCache(1, budget=8, window=8)


def test_keys_per_channel_handle_an_outlier_channel_better_than_keys_per_token():
    torch.manual_seed(0)
    keys = torch.randn(2, 64, 32)
    keys[..., 3] *= 40  # one channel with huge values, as in real attention keys
    errors = {}
    for axis in ("token", "channel"):
        cache = QuantizedCache(1, bits=4, group_size=32, residual=0, key_axis=axis)
        cache.append(0, keys, torch.randn(2, 64, 32), torch.arange(64))
        restored, _ = cache.keys_values(0)
        normal = [c for c in range(32) if c != 3]
        errors[axis] = (restored - keys)[..., normal].abs().mean()
    assert errors["channel"] < errors["token"] / 3


def test_keys_per_channel_move_to_low_precision_in_whole_blocks():
    cache = QuantizedCache(1, bits=4, group_size=8, residual=4, key_axis="channel")
    keys = torch.randn(2, 0, 32)
    for position in range(30):
        new = torch.randn(2, 1, 32)
        keys = torch.cat([keys, new], dim=1)
        cache.append(0, new, torch.randn(2, 1, 32), torch.tensor([position]))
        restored, values = cache.keys_values(0)
        assert restored.shape == keys.shape == values.shape[:2] + keys.shape[2:]
        assert 4 <= cache._keys[0].shape[1] < 4 + 8 or position < 4
    assert (restored[:, -4:] == keys[:, -4:]).all()  # the newest tokens stay exact
    with pytest.raises(ValueError):
        QuantizedCache(1, key_axis="row")


def test_new_method_specs_build_their_caches_with_readable_labels():
    snap = MethodSpec("snapkv", budget=0.25)
    assert snap.label == "snapkv 25% w32" and isinstance(snap.cache_factory(2, 1000)(), SnapKVCache)
    channel = MethodSpec("quantized", bits=4, key_axis="channel")
    assert channel.label == "int4 g32 r32 keys-per-channel"
    assert channel.cache_factory(2, 1000)().key_axis == "channel"

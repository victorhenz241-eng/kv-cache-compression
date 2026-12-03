"""The one place that turns a method description into a cache.

A :class:`MethodSpec` is plain data (it lives in config files and result
files). :meth:`MethodSpec.cache_factory` builds the matching cache for one
prompt. Memory budgets are a fraction of the prompt length, so "25%" means
the same thing for a 1,000-token and a 4,000-token document.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

from models.advanced import HeavyHitterCache, QuantizedCache, SnapKVCache
from models.baseline import FullCache, SlidingWindowCache
from models.utils import KVCache

KINDS = ("full", "no_cache", "window", "heavy_hitter", "snapkv", "quantized")
MIN_BUDGET = 16


@dataclass(frozen=True)
class MethodSpec:
    """How to store the cache for one run.

    Attributes:
        kind: one of ``full``, ``no_cache``, ``window``, ``heavy_hitter``, ``snapkv``, ``quantized``.
        budget: tokens kept, as a fraction of the prompt length (eviction methods).
        n_sink: first tokens always kept (eviction methods).
        recent_fraction: share of the non-sink budget kept for recent tokens (heavy hitter).
        bits: 4 or 8 (quantized).
        group_size: numbers sharing one scale (quantized).
        residual: newest tokens kept exact (quantized).
        key_axis: ``token`` or ``channel``, how keys are grouped (quantized).
        window: last prompt tokens used to score the others (snapkv).
    """

    kind: str
    budget: float = 1.0
    n_sink: int = 4
    recent_fraction: float = 0.5
    bits: int = 4
    group_size: int = 32
    residual: int = 32
    key_axis: str = "token"
    window: int = 32

    def __post_init__(self) -> None:
        """Reject impossible settings when the spec is created, not later."""
        if self.kind not in KINDS:
            raise ValueError(f"unknown method kind {self.kind!r}; expected one of {KINDS}")
        if not 0.0 < self.budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")

    @property
    def label(self) -> str:
        """Short readable name used in tables and charts."""
        if self.kind == "window":
            return f"window {self.budget:.0%} sink{self.n_sink}"
        if self.kind == "heavy_hitter":
            return f"heavy-hitter {self.budget:.0%} sink{self.n_sink} recent{self.recent_fraction:.2f}"
        if self.kind == "snapkv":
            return f"snapkv {self.budget:.0%} w{self.window}"
        if self.kind == "quantized":
            keys = " keys-per-channel" if self.key_axis == "channel" else ""
            return f"int{self.bits} g{self.group_size} r{self.residual}{keys}"
        return self.kind.replace("_", " ")

    def budget_tokens(self, prompt_tokens: int) -> int:
        """Absolute token budget for a prompt of this length."""
        return max(self.n_sink + MIN_BUDGET, round(self.budget * prompt_tokens))

    def cache_factory(self, n_layers: int, prompt_tokens: int) -> Callable[[], KVCache]:
        """A function that makes a fresh, empty cache of this kind."""
        budget = self.budget_tokens(prompt_tokens)
        if self.kind in ("full", "no_cache"):
            return lambda: FullCache(n_layers)
        if self.kind == "window":
            return lambda: SlidingWindowCache(n_layers, budget, self.n_sink)
        if self.kind == "heavy_hitter":
            return lambda: HeavyHitterCache(n_layers, budget, self.n_sink, self.recent_fraction)
        if self.kind == "snapkv":
            return lambda: SnapKVCache(n_layers, max(budget, 2 * self.window), self.window)
        return lambda: QuantizedCache(n_layers, self.bits, self.group_size, self.residual, self.key_axis)

    def as_dict(self) -> dict:
        """Plain dictionary for JSON files."""
        return asdict(self)

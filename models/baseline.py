"""Reference caches: keep everything, or keep a fixed window.

* :class:`FullCache` is the normal KV cache: exact, but grows without limit.
* :class:`SlidingWindowCache` keeps a fixed number of tokens: the first few
  ("attention sinks") and the most recent ones. This is the StreamingLLM idea
  (Xiao et al., 2024). With ``n_sink=0`` it is a plain recency window.

The "no cache" baseline (recompute everything at every step) needs no class:
see ``generate(..., use_cache=False)`` in ``src/engine.py``.
"""

from __future__ import annotations

import torch

from models.utils import KVCache


class FullCache(KVCache):
    """Keeps every token. The reference every compressed cache is compared to."""

    name = "full"


class SlidingWindowCache(KVCache):
    """Keeps the first ``n_sink`` tokens and the most recent ones, ``budget`` tokens per layer."""

    name = "window"

    def __init__(self, n_layers: int, budget: int, n_sink: int = 4) -> None:
        super().__init__(n_layers)
        if not 0 <= n_sink < budget:
            raise ValueError("need 0 <= n_sink < budget")
        self.budget = budget
        self.n_sink = n_sink

    def _keep_indices(self, layer: int) -> torch.Tensor | None:
        n = self.length(layer)
        if n <= self.budget:
            return None
        recent = self.budget - self.n_sink
        sinks = torch.arange(self.n_sink)
        tail = torch.arange(n - recent, n)
        return torch.cat([sinks, tail]).to(self._positions[layer].device)

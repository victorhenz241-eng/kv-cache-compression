"""Compressed caches that use more information than token order.

* :class:`HeavyHitterCache` evicts the tokens that received the least
  attention so far, keeping sinks and a recent window (H2O, Zhang et al., 2023).
* :class:`QuantizedCache` keeps every token but stores keys and values with
  8 or 4 bits instead of 16 or 32, with the most recent tokens kept exact
  (the residual idea of KIVI, Liu et al., 2024).
"""

from __future__ import annotations

import torch

from models.utils import KVCache, QuantizedTensor, _size, dequantize, quantize


class HeavyHitterCache(KVCache):
    """Attention-guided eviction with a fixed ``budget`` of tokens per layer.

    The budget is split into: ``n_sink`` first tokens, a recent window of
    ``recent_fraction`` of the rest, and the remaining slots for the tokens
    with the highest accumulated attention ("heavy hitters"). One decision is
    shared by all heads of a layer, so tensors stay rectangular.
    """

    name = "heavy_hitter"

    def __init__(self, n_layers: int, budget: int, n_sink: int = 4, recent_fraction: float = 0.5) -> None:
        super().__init__(n_layers)
        if not 0 <= n_sink < budget or not 0.0 <= recent_fraction <= 1.0:
            raise ValueError("need 0 <= n_sink < budget and 0 <= recent_fraction <= 1")
        self.budget = budget
        self.n_sink = n_sink
        self.recent = int(recent_fraction * (budget - n_sink))
        self.heavy = budget - n_sink - self.recent

    def _keep_indices(self, layer: int) -> torch.Tensor | None:
        n = self.length(layer)
        if n <= self.budget:
            return None
        device = self._positions[layer].device
        middle_start, middle_end = self.n_sink, n - self.recent
        middle_scores = self._scores[layer][middle_start:middle_end]
        top = torch.topk(middle_scores, self.heavy).indices + middle_start
        keep = torch.cat(
            [
                torch.arange(self.n_sink, device=device),
                top,
                torch.arange(middle_end, n, device=device),
            ]
        )
        return keep.sort().values

    def nbytes(self) -> int:
        """Keys and values plus the attention scores this method must keep."""
        return super().nbytes() + sum(_size(s) for s in self._scores)


class QuantizedCache(KVCache):
    """Keeps every token; stores all but the ``residual`` newest tokens at ``bits`` bits."""

    name = "quantized"

    def __init__(self, n_layers: int, bits: int = 4, group_size: int = 32, residual: int = 32) -> None:
        super().__init__(n_layers)
        self.bits = bits
        self.group_size = group_size
        self.residual = residual
        self._qkeys: list[QuantizedTensor | None] = [None] * n_layers
        self._qvalues: list[QuantizedTensor | None] = [None] * n_layers

    def _store(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        super()._store(layer, keys, values)  # new tokens go to the exact tail first
        overflow = self._keys[layer].shape[1] - self.residual
        if overflow <= 0:
            return
        old_k, self._keys[layer] = (
            self._keys[layer][:, :overflow],
            self._keys[layer][:, overflow:],
        )
        old_v, self._values[layer] = (
            self._values[layer][:, :overflow],
            self._values[layer][:, overflow:],
        )
        qk, qv = (
            quantize(old_k, self.bits, self.group_size),
            quantize(old_v, self.bits, self.group_size),
        )
        self._qkeys[layer] = qk if self._qkeys[layer] is None else self._qkeys[layer].cat(qk)
        self._qvalues[layer] = qv if self._qvalues[layer] is None else self._qvalues[layer].cat(qv)

    def keys_values(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized old tokens followed by the exact recent ones."""
        keys, values = self._keys[layer], self._values[layer]
        qk, qv = self._qkeys[layer], self._qvalues[layer]
        if qk is None or qv is None:
            return super().keys_values(layer)
        return (
            torch.cat([dequantize(qk, keys.dtype), keys], dim=1),
            torch.cat([dequantize(qv, values.dtype), values], dim=1),
        )

    def nbytes(self) -> int:
        """Exact tail plus quantized codes, scales and minimums."""
        quantized = sum(q.nbytes() for q in self._qkeys if q) + sum(q.nbytes() for q in self._qvalues if q)
        return super().nbytes() + quantized

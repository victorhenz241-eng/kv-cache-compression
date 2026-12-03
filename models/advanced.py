"""Compressed caches that use more information than token order.

* :class:`HeavyHitterCache` evicts the tokens that received the least
  attention so far, keeping sinks and a recent window (H2O, Zhang et al., 2023).
* :class:`SnapKVCache` reads the whole prompt first, then keeps the tokens the
  question attends to most (SnapKV, Li et al., 2024).
* :class:`QuantizedCache` keeps every token but stores keys and values with
  8 or 4 bits instead of 16 or 32, with the most recent tokens kept exact
  (the residual idea of KIVI, Liu et al., 2024). Keys can be grouped per token
  or, as KIVI recommends, per channel.
"""

from __future__ import annotations

import torch
from torch import nn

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


class SnapKVCache(KVCache):
    """Evicts once, after the whole prompt has been read, guided by the question.

    The last ``window`` prompt tokens (the question and the chat template
    around it) act as an observation window: each earlier token is scored by
    the attention those tokens pay to it, summed over heads, then smoothed
    over ``pool`` neighbours so that a multi-token number is kept whole.
    The window is always kept; the best-scored earlier tokens fill the rest
    of the ``budget``. Tokens generated afterwards are all kept.

    Trade-off against streaming eviction: the whole prompt sits in memory
    once while it is read, so memory falls only for answering, not for reading.
    """

    name = "snapkv"
    reads_whole_prompt = True

    def __init__(self, n_layers: int, budget: int, window: int = 32, pool: int = 7) -> None:
        super().__init__(n_layers)
        if not 0 < window < budget or pool < 1 or pool % 2 == 0:
            raise ValueError("need 0 < window < budget and an odd pool size")
        self.budget = budget
        self.window = window
        self.pool = pool
        self._evicted = [False] * n_layers

    def observe(self, layer: int, attention: torch.Tensor) -> None:
        """Score tokens by the attention from the last ``window`` queries of the prompt."""
        if self._evicted[layer] or attention.shape[1] < self.window:
            return
        self._scores[layer] = attention[:, -self.window :].float().sum(dim=(0, 1))

    def _keep_indices(self, layer: int) -> torch.Tensor | None:
        n = self.length(layer)
        if self._evicted[layer] or n <= self.budget:
            return None
        self._evicted[layer] = True
        older = n - self.window
        scores = self._scores[layer][:older].view(1, 1, older)
        smoothed = nn.functional.avg_pool1d(scores, self.pool, stride=1, padding=self.pool // 2).flatten()
        best = torch.topk(smoothed, self.budget - self.window).indices
        window = torch.arange(older, n, device=best.device)
        return torch.cat([best, window]).sort().values


class QuantizedCache(KVCache):
    """Keeps every token; stores all but the ``residual`` newest tokens at ``bits`` bits.

    ``key_axis`` says which numbers share a scale in the keys:

    * ``"token"``: the ``group_size`` channels of one token (values always work this way);
    * ``"channel"``: one channel across ``group_size`` consecutive tokens (KIVI). Keys
      have a few channels with very large values; per token, those outliers
      stretch the scale and crush every other channel to a handful of levels.
      Per channel, each outlier channel gets its own scale. Tokens move to the
      quantized part in whole blocks of ``group_size``, so the exact tail holds
      between ``residual`` and ``residual + group_size - 1`` tokens.
    """

    name = "quantized"

    def __init__(
        self, n_layers: int, bits: int = 4, group_size: int = 32, residual: int = 32, key_axis: str = "token"
    ) -> None:
        super().__init__(n_layers)
        if key_axis not in ("token", "channel"):
            raise ValueError("key_axis must be 'token' or 'channel'")
        self.bits = bits
        self.group_size = group_size
        self.residual = residual
        self.key_axis = key_axis
        self._qkeys: list[QuantizedTensor | None] = [None] * n_layers
        self._qvalues: list[QuantizedTensor | None] = [None] * n_layers

    def _store(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        super()._store(layer, keys, values)  # new tokens go to the exact tail first
        overflow = self._keys[layer].shape[1] - self.residual
        if self.key_axis == "channel":
            overflow -= overflow % self.group_size  # whole blocks of tokens only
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
            self._quantize_keys(old_k),
            quantize(old_v, self.bits, self.group_size),
        )
        self._qkeys[layer] = qk if self._qkeys[layer] is None else self._join_keys(self._qkeys[layer], qk)
        self._qvalues[layer] = qv if self._qvalues[layer] is None else self._qvalues[layer].cat(qv)

    def _join_keys(self, old: QuantizedTensor, new: QuantizedTensor) -> QuantizedTensor:
        if self.key_axis == "token":
            return old.cat(new)
        # channel layout (kv, d, tokens): groups are along tokens, so blocks join on the group axis
        shape = (*old.shape[:-1], old.shape[-1] + new.shape[-1])
        return QuantizedTensor(
            torch.cat([old.packed, new.packed], dim=-2),
            torch.cat([old.scale, new.scale], dim=-2),
            torch.cat([old.minimum, new.minimum], dim=-2),
            old.bits,
            shape,
        )

    def _quantize_keys(self, keys: torch.Tensor) -> QuantizedTensor:
        if self.key_axis == "token":
            return quantize(keys, self.bits, self.group_size)
        # (kv, tokens, d) -> (kv, d, tokens): groups now run along tokens, one channel each
        return quantize(keys.transpose(1, 2).contiguous(), self.bits, self.group_size)

    def _dequantize_keys(self, q: QuantizedTensor, dtype: torch.dtype) -> torch.Tensor:
        keys = dequantize(q, dtype)
        return keys if self.key_axis == "token" else keys.transpose(1, 2)

    def keys_values(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized old tokens followed by the exact recent ones."""
        keys, values = self._keys[layer], self._values[layer]
        qk, qv = self._qkeys[layer], self._qvalues[layer]
        if qk is None or qv is None:
            return super().keys_values(layer)
        return (
            torch.cat([self._dequantize_keys(qk, keys.dtype), keys], dim=1),
            torch.cat([dequantize(qv, values.dtype), values], dim=1),
        )

    def nbytes(self) -> int:
        """Exact tail plus quantized codes, scales and minimums."""
        quantized = sum(q.nbytes() for q in self._qkeys if q) + sum(q.nbytes() for q in self._qvalues if q)
        return super().nbytes() + quantized

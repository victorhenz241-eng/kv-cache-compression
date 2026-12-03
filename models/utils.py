"""Shared building blocks for every KV cache in this project.

Plain-language picture: while a transformer reads text, every layer stores a
*key* and a *value* vector for every token it has seen. Later tokens compare
their *query* with all stored keys (attention) and mix the stored values.
That store is the KV cache. It grows by one entry per token per layer, which
is why long documents need a lot of memory.

This module defines the one interface every cache implements
(:class:`KVCache`) and the number-squeezing helpers used by the quantized
cache. Batch size is always 1: one document at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelShape:
    """The sizes of a model that decide how big its KV cache is."""

    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int

    def full_cache_bytes(self, n_tokens: int, bytes_per_value: int) -> int:
        """Theoretical size of an uncompressed cache: 2 (K and V) x layers x KV heads x head size x tokens."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * n_tokens * bytes_per_value


class KVCache:
    """Full-precision cache with hooks that compressed caches override.

    Storage per layer (``kv`` = number of key/value heads, ``n`` = tokens kept,
    ``d`` = head size):

    * keys and values, each ``(kv, n, d)``, already rotated by RoPE, so a
      token keeps its original position even after others are evicted;
    * ``positions``: the original position of each kept token;
    * ``scores``: attention each kept token has received so far (used by
      attention-guided eviction; ignored by the others).

    Only keys and values (and quantization scales) count as cache memory:
    positions and scores are bookkeeping that a production system would not
    need, except scores for attention-guided eviction, which counts them.
    """

    name = "full"

    def __init__(self, n_layers: int) -> None:
        self._keys: list[torch.Tensor | None] = [None] * n_layers
        self._values: list[torch.Tensor | None] = [None] * n_layers
        self._positions: list[torch.Tensor | None] = [None] * n_layers
        self._scores: list[torch.Tensor | None] = [None] * n_layers
        self.peak_nbytes = 0

    @property
    def n_layers(self) -> int:
        """Number of layers this cache serves."""
        return len(self._keys)

    def length(self, layer: int) -> int:
        """Tokens currently kept in one layer."""
        positions = self._positions[layer]
        return 0 if positions is None else int(positions.numel())

    def append(
        self,
        layer: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Store the keys and values of new tokens, ``(kv, t, d)`` each."""
        self._store(layer, keys, values)
        new_scores = torch.zeros(positions.numel(), dtype=torch.float32, device=positions.device)
        self._positions[layer] = _cat(self._positions[layer], positions)
        self._scores[layer] = _cat(self._scores[layer], new_scores)
        self.peak_nbytes = max(self.peak_nbytes, self.nbytes())

    def keys_values(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of every kept token, in full precision, for attention."""
        keys, values = self._keys[layer], self._values[layer]
        if keys is None or values is None:
            raise ValueError(f"layer {layer} is empty")
        return keys, values

    def observe(self, layer: int, attention: torch.Tensor) -> None:
        """Add the attention just paid to each kept token.

        Args:
            layer: layer index.
            attention: ``(heads, t_new, n_kept)`` softmax weights of the step
                that just ran, columns in the same order as the cache.
        """
        received = attention.float().sum(dim=(0, 1))
        self._scores[layer] = self._scores[layer] + received

    def compress(self) -> None:
        """Enforce the cache's budget after a step. The full cache keeps everything."""
        for layer in range(self.n_layers):
            keep = self._keep_indices(layer)
            if keep is not None:
                self._select(layer, keep)

    def kept_positions(self, layer: int) -> torch.Tensor:
        """Original positions of the tokens kept in one layer, in order."""
        positions = self._positions[layer]
        return torch.empty(0, dtype=torch.long) if positions is None else positions.cpu()

    def nbytes(self) -> int:
        """Memory used by the stored keys and values, in bytes."""
        return sum(_size(t) for t in self._keys) + sum(_size(t) for t in self._values)

    # -- hooks for subclasses -------------------------------------------------

    def _store(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        self._keys[layer] = _cat(self._keys[layer], keys, dim=1)
        self._values[layer] = _cat(self._values[layer], values, dim=1)

    def _keep_indices(self, layer: int) -> torch.Tensor | None:
        """Indices (into the kept tokens) to keep, or None to keep all."""
        del layer
        return None

    def _select(self, layer: int, keep: torch.Tensor) -> None:
        self._keys[layer] = self._keys[layer][:, keep]
        self._values[layer] = self._values[layer][:, keep]
        self._positions[layer] = self._positions[layer][keep]
        self._scores[layer] = self._scores[layer][keep]


def _cat(old: torch.Tensor | None, new: torch.Tensor, dim: int = 0) -> torch.Tensor:
    return new if old is None else torch.cat([old, new], dim=dim)


def _size(tensor: torch.Tensor | None) -> int:
    return 0 if tensor is None else tensor.numel() * tensor.element_size()


@dataclass
class QuantizedTensor:
    """Numbers squeezed to ``bits`` bits, with one scale and minimum per group.

    ``packed`` holds the integer codes. At 4 bits two codes share one byte,
    so the tensor really takes half the memory of 8 bits.
    """

    packed: torch.Tensor
    scale: torch.Tensor
    minimum: torch.Tensor
    bits: int
    shape: tuple[int, ...]

    def nbytes(self) -> int:
        """Memory of codes plus scales and minimums."""
        return _size(self.packed) + _size(self.scale) + _size(self.minimum)

    def cat(self, other: QuantizedTensor) -> QuantizedTensor:
        """Join two quantized tensors along the token dimension (dim 1)."""
        shape = (self.shape[0], self.shape[1] + other.shape[1], *self.shape[2:])
        return QuantizedTensor(
            torch.cat([self.packed, other.packed], dim=1),
            torch.cat([self.scale, other.scale], dim=1),
            torch.cat([self.minimum, other.minimum], dim=1),
            self.bits,
            shape,
        )


def quantize(x: torch.Tensor, bits: int, group_size: int) -> QuantizedTensor:
    """Asymmetric min-max quantization in groups along the last dimension.

    Each group of ``group_size`` numbers is mapped to integers 0..2^bits-1
    using its own minimum and step size.
    """
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if x.shape[-1] % group_size:
        raise ValueError(f"last dimension {x.shape[-1]} is not a multiple of group size {group_size}")
    groups = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    minimum = groups.amin(dim=-1, keepdim=True)
    levels = 2**bits - 1
    scale = ((groups.amax(dim=-1, keepdim=True) - minimum) / levels).clamp(min=1e-8)
    codes = ((groups - minimum) / scale).round().clamp(0, levels).to(torch.uint8)
    if bits == 4:
        codes = codes[..., 0::2] | (codes[..., 1::2] << 4)  # two 4-bit codes per byte
    return QuantizedTensor(codes, scale.half(), minimum.half(), bits, tuple(x.shape))


def dequantize(q: QuantizedTensor, dtype: torch.dtype) -> torch.Tensor:
    """Rebuild approximate numbers from a :class:`QuantizedTensor`."""
    codes = q.packed
    if q.bits == 4:
        low, high = codes & 0x0F, codes >> 4
        codes = torch.stack([low, high], dim=-1).flatten(-2)
    values = codes.float() * q.scale.float() + q.minimum.float()
    return values.reshape(q.shape).to(dtype)

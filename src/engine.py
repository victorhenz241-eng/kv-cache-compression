"""A hand-written forward pass of the Qwen2 transformer, with a pluggable KV cache.

Hugging Face is used for two things only: loading the weights, and checking
that this code gives the same numbers as its own implementation. Everything
the project studies happens here: rotary positions, attention over the
cached keys, and handing each step's attention weights to the cache so it
can decide what to evict.

One step of :meth:`Engine.forward`, for every layer:

1. normalise the input, project it to queries, keys and values;
2. rotate queries and keys by their position (RoPE);
3. store the new keys and values in the cache;
4. attend from the new queries to every kept key (older kept tokens are all
   visible; new tokens see each other causally);
5. tell the cache how much attention each kept token received;
6. mix the values, project back, add the MLP block.

After a whole step the cache may evict tokens (``cache.compress()``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from models.utils import KVCache, ModelShape


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Root-mean-square normalisation, computed in float32 like the reference."""
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swap the two halves of the last dimension and negate the first: the RoPE rotation trick."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


class Engine:
    """Runs a Hugging Face ``Qwen2ForCausalLM`` with this project's own attention and cache.

    Args:
        model: a loaded Qwen2 model (its weights are used, not its forward pass).
    """

    def __init__(self, model: nn.Module) -> None:
        config = model.config
        if getattr(config, "rope_scaling", None) not in (None, {}):
            raise ValueError("RoPE scaling is not supported")
        if getattr(config, "use_sliding_window", False):
            raise ValueError("sliding-window attention models are not supported")
        self.model = model.eval()
        self.config = config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.shape = ModelShape(
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
        )
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        steps = torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim
        self.inv_freq = (1.0 / (config.rope_theta**steps)).to(self.device)

    def n_parameters(self) -> int:
        """Number of weights in the model."""
        return sum(p.numel() for p in self.model.parameters())

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        angles = torch.cat([freqs, freqs], dim=-1)
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    def _attention(self, layer: int, x: torch.Tensor, positions: torch.Tensor, cache: KVCache) -> torch.Tensor:
        block = self.model.model.layers[layer].self_attn
        shape = self.shape
        t = x.shape[0]
        q = block.q_proj(x).view(t, shape.n_heads, shape.head_dim).transpose(0, 1)
        k = block.k_proj(x).view(t, shape.n_kv_heads, shape.head_dim).transpose(0, 1)
        v = block.v_proj(x).view(t, shape.n_kv_heads, shape.head_dim).transpose(0, 1)
        cos, sin = self._rope(positions)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        cache.append(layer, k, v, positions)
        keys, values = cache.keys_values(layer)
        n_old = keys.shape[1] - t
        group = shape.n_heads // shape.n_kv_heads  # query heads sharing one key/value head (GQA)
        keys = keys.repeat_interleave(group, dim=0)
        values = values.repeat_interleave(group, dim=0)

        scores = (q @ keys.transpose(1, 2)) * shape.head_dim**-0.5
        # New token i may see every older kept token and new tokens 0..i.
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        visible = torch.cat([torch.ones(t, n_old, dtype=torch.bool, device=x.device), causal], dim=1)
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        cache.observe(layer, weights)
        out = (weights @ values).transpose(0, 1).reshape(t, shape.n_heads * shape.head_dim)
        return block.o_proj(out)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache,
        all_logits: bool = False,
    ) -> torch.Tensor:
        """Run new tokens through the model, updating ``cache``.

        Args:
            input_ids: ``(t,)`` token ids of the new tokens.
            positions: ``(t,)`` their positions in the whole text.
            cache: the cache to read from and write to.
            all_logits: return logits for every new token (for perplexity),
                otherwise only for the last one.

        Returns:
            ``(t, vocab)`` or ``(1, vocab)`` float32 logits.
        """
        decoder = self.model.model
        config = self.config
        x = decoder.embed_tokens(input_ids.to(self.device))
        positions = positions.to(self.device)
        for index, layer in enumerate(decoder.layers):
            x = x + self._attention(
                index,
                rms_norm(x, layer.input_layernorm.weight, config.rms_norm_eps),
                positions,
                cache,
            )
            h = rms_norm(x, layer.post_attention_layernorm.weight, config.rms_norm_eps)
            x = x + layer.mlp.down_proj(nn.functional.silu(layer.mlp.gate_proj(h)) * layer.mlp.up_proj(h))
        x = rms_norm(x if all_logits else x[-1:], decoder.norm.weight, config.rms_norm_eps)
        return self.model.lm_head(x).float()


def synchronize(device: torch.device) -> None:
    """Wait for the GPU to finish, so timings measure real work."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def prefill(engine: Engine, ids: torch.Tensor, cache: KVCache, chunk_size: int, start: int = 0) -> torch.Tensor:
    """Feed ``ids`` in chunks, letting the cache compress after each chunk. Returns the last logits."""
    logits = None
    for begin in range(0, ids.numel(), chunk_size):
        piece = ids[begin : begin + chunk_size]
        positions = torch.arange(start + begin, start + begin + piece.numel())
        logits = engine.forward(piece, positions, cache)
        cache.compress()
    if logits is None:
        raise ValueError("cannot prefill an empty prompt")
    return logits


@dataclass
class Generation:
    """What one generation produced and what it cost.

    Attributes:
        token_ids: generated tokens (without the prompt).
        ttft_s: time to first token: reading the prompt plus the first token.
        seconds_per_token: mean time of each later token.
        peak_cache_bytes: largest cache size reached at any moment.
        final_cache_bytes: cache size at the end.
        kept_positions: per layer, original positions still in the cache at the end.
    """

    token_ids: list[int]
    ttft_s: float
    seconds_per_token: float
    peak_cache_bytes: int
    final_cache_bytes: int
    kept_positions: list[list[int]] = field(default_factory=list)


def generate(
    engine: Engine,
    prompt_ids: torch.Tensor,
    make_cache: Callable[[], KVCache],
    max_new_tokens: int,
    chunk_size: int = 256,
    stop_ids: frozenset[int] = frozenset(),
    use_cache: bool = True,
) -> Generation:
    """Greedy decoding of up to ``max_new_tokens`` tokens.

    With ``use_cache=False`` the whole text is re-read for every new token
    (the "no cache" baseline): same output, much slower.
    """
    cache = make_cache()
    if getattr(cache, "reads_whole_prompt", False):  # e.g. SnapKV decides only after the question
        chunk_size = prompt_ids.numel()
    started = time.perf_counter()
    logits = prefill(engine, prompt_ids, cache, chunk_size)
    tokens: list[int] = []
    step_times: list[float] = []
    peak = cache.peak_nbytes
    for step in range(max_new_tokens):
        token = int(logits[-1].argmax())
        synchronize(engine.device)
        now = time.perf_counter()
        if step == 0:
            ttft = now - started
        else:
            step_times.append(now - started)
        if token in stop_ids:
            break
        tokens.append(token)
        started = time.perf_counter()
        position = prompt_ids.numel() + len(tokens) - 1
        if use_cache:
            logits = engine.forward(torch.tensor([token]), torch.tensor([position]), cache)
            cache.compress()
        else:
            peak = max(peak, cache.peak_nbytes)
            cache = make_cache()
            logits = prefill(engine, torch.cat([prompt_ids, torch.tensor(tokens)]), cache, chunk_size)
    peak = max(peak, cache.peak_nbytes)
    kept = [cache.kept_positions(layer).tolist() for layer in range(cache.n_layers)]
    per_token = sum(step_times) / len(step_times) if step_times else 0.0
    return Generation(tokens, ttft, per_token, peak, cache.nbytes(), kept)


@torch.no_grad()
def perplexity(
    engine: Engine,
    ids: torch.Tensor,
    make_cache: Callable[[], KVCache],
    chunk_size: int = 64,
) -> float:
    """Perplexity of ``ids`` read in chunks through a (possibly compressed) cache.

    Every token is predicted from what the cache still holds at that moment,
    so eviction or quantization errors show up as a higher perplexity.
    """
    cache = make_cache()
    total, count = 0.0, 0
    for begin in range(0, ids.numel() - 1, chunk_size):
        piece = ids[begin : begin + chunk_size]
        targets = ids[begin + 1 : begin + 1 + piece.numel()].to(engine.device)
        logits = engine.forward(piece, torch.arange(begin, begin + piece.numel()), cache, all_logits=True)
        cache.compress()
        logits = logits[: targets.numel()]
        total += float(nn.functional.cross_entropy(logits, targets, reduction="sum"))
        count += targets.numel()
    return float(torch.exp(torch.tensor(total / count)))

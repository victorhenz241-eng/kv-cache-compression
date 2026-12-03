"""Load a model, answer one question with a chosen cache, and check the engine.

Used by the experiment runner, the demo and ``make check-model``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import torch

from src.engine import Engine, Generation, generate
from src.methods import MethodSpec
from src.preprocessing import (
    Task,
    build_prompt,
    encode_message,
    tokens_in,
    user_message,
    vocabulary_text,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TINY = "tiny-random"
MAX_DOCUMENT_CHARS = 60_000


def pick_device() -> torch.device:
    """``KVC_DEVICE`` if set, else CUDA, then Apple's GPU (MPS), then the CPU."""
    if os.environ.get("KVC_DEVICE"):
        return torch.device(os.environ["KVC_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tiny_random_model():
    """A 2-layer Qwen2 with random weights and a tokenizer built offline.

    Same weights every call. Used by the tests and by the demo when the real
    model cannot be downloaded. Its answers are nonsense; its numbers
    (memory, shapes) and code paths are real.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)]
    )
    raw.train_from_iterator(
        [vocabulary_text()],
        trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[EOS]"]),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    config = Qwen2Config(
        vocab_size=tokenizer.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192, rope_theta=1_000_000.0,
        tie_word_embeddings=True, use_sliding_window=False, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config)
    model.config._attn_implementation = "eager"
    return model.eval(), tokenizer


def load_model(name: str = DEFAULT_MODEL, device: torch.device | None = None):
    """Load ``(model, tokenizer)``: a Hugging Face model id or local folder, or ``tiny-random``."""
    if name == TINY:
        return tiny_random_model()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, attn_implementation="eager")
    return model.to(device or pick_device()).eval(), tokenizer


def stop_ids(tokenizer) -> frozenset[int]:
    """Token ids that end an answer (end of sequence and, for Qwen, end of turn)."""
    ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() else None
    return frozenset(ids | ({end_of_turn} if end_of_turn is not None else set()))


def first_number(text: str) -> str | None:
    """The first run of digits in a model's answer, or None."""
    match = re.search(r"\d+", text)
    return match.group(0) if match else None


@dataclass(frozen=True)
class Answer:
    """One question answered with one cache method."""

    text: str
    number: str | None
    generation: Generation
    prompt_tokens: int
    needle_span: tuple[int, int]

    def needle_kept(self) -> float:
        """Share of needle tokens still in the cache at the end, averaged over layers (0 to 1)."""
        start, end = self.needle_span
        needle = set(range(start, end))
        shares = [len(needle.intersection(kept)) / len(needle) for kept in self.generation.kept_positions]
        return sum(shares) / len(shares) if shares else 1.0


def answer_task(
    engine: Engine,
    tokenizer,
    task: Task,
    method: MethodSpec,
    max_new_tokens: int = 12,
    chunk_size: int = 256,
) -> Answer:
    """Answer one task with one cache method."""
    ids, span = build_prompt(task, tokenizer)
    prompt = torch.tensor(ids)
    factory = method.cache_factory(engine.shape.n_layers, len(ids))
    result = generate(
        engine,
        prompt,
        factory,
        max_new_tokens,
        chunk_size,
        stop_ids(tokenizer),
        use_cache=method.kind != "no_cache",
    )
    text = tokenizer.decode(result.token_ids, skip_special_tokens=True)
    return Answer(text, first_number(text), result, len(ids), span)


def check_against_reference(model, tokenizer, prompts: list[str], max_new_tokens: int = 16) -> list[dict]:
    """Compare the engine with Hugging Face's own forward pass and greedy generation.

    For each prompt: largest difference between the two sets of logits, and
    whether the generated tokens are identical.
    """
    engine = Engine(model)
    rows = []
    for prompt in prompts:
        ids = torch.tensor(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            reference_logits = model(ids[None].to(engine.device)).logits[0].float()
            reference = model.generate(
                ids[None].to(engine.device), max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.0,  # plain greedy: Qwen's default config adds a 1.1 penalty
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )[0, ids.numel():].tolist()  # fmt: skip
        from models.baseline import FullCache

        ours_logits = engine.forward(
            ids,
            torch.arange(ids.numel()),
            FullCache(engine.shape.n_layers),
            all_logits=True,
        )
        ours = generate(
            engine,
            ids,
            lambda: FullCache(engine.shape.n_layers),
            max_new_tokens,
            stop_ids=stop_ids(tokenizer),
        )
        n = len(ours.token_ids)
        rows.append(
            {
                "prompt": prompt[:60],
                "max_logit_diff": float((reference_logits - ours_logits).abs().max()),
                "same_tokens": ours.token_ids == reference[:n]
                and (n == len(reference) or reference[n] in stop_ids(tokenizer)),
            }
        )
    return rows


class InputError(ValueError):
    """User input the demo cannot use, with a message fit to show."""


@dataclass(frozen=True)
class FreeAnswer:
    """An answer to any document and question, plus what the demo needs to draw.

    Attributes:
        text: the model's reply.
        generation: timings and memory.
        document_tokens: the document's tokens, as text pieces.
        kept_share: for each document token, the share of layers that still
            hold it at the end (1 = kept everywhere, 0 = evicted everywhere).
    """

    text: str
    generation: Generation
    prompt_tokens: int
    document_tokens: list[str]
    kept_share: list[float]


def check_input(document: str, question: str) -> None:
    """Refuse empty or oversized input with a readable message."""
    if not document.strip():
        raise InputError("The document is empty. Paste some text, upload a .txt file or pick an example.")
    if not question.strip():
        raise InputError("The question is empty. Ask something the document answers.")
    if len(document) > MAX_DOCUMENT_CHARS:
        raise InputError(
            f"The document is too long ({len(document):,} characters; the limit is {MAX_DOCUMENT_CHARS:,})."
        )


def ask(
    engine: Engine,
    tokenizer,
    document: str,
    question: str,
    method: MethodSpec,
    max_new_tokens: int = 24,
    chunk_size: int = 256,
) -> FreeAnswer:
    """Answer a question about any document with one cache method."""
    check_input(document, question)
    text, ids, offsets = encode_message(user_message(document, question, number_only=False), tokenizer)
    doc_start = text.index(document)
    first, last = tokens_in(offsets, doc_start, doc_start + len(document))
    factory = method.cache_factory(engine.shape.n_layers, len(ids))
    result = generate(
        engine,
        torch.tensor(ids),
        factory,
        max_new_tokens,
        chunk_size,
        stop_ids(tokenizer),
        use_cache=method.kind != "no_cache",
    )
    kept_sets = [set(layer) for layer in result.kept_positions]
    shares = [sum(i in kept for kept in kept_sets) / len(kept_sets) for i in range(first, last)]
    # each piece runs from the end of the previous token, so spaces between tokens are kept
    starts = [doc_start] + [offsets[i - 1][1] for i in range(first + 1, last)]
    pieces = [text[start : offsets[i][1]] for start, i in zip(starts, range(first, last), strict=True)]
    return FreeAnswer(
        tokenizer.decode(result.token_ids, skip_special_tokens=True).strip(),
        result,
        len(ids),
        pieces,
        shares,
    )


def main() -> None:
    """``python -m src.inference --check``: compare the engine with Hugging Face on real weights."""
    import argparse

    parser = argparse.ArgumentParser(description="Check the hand-written engine against Hugging Face.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the comparison (exit code 1 if it fails)",
    )
    args = parser.parse_args()
    if not args.check:
        parser.print_help()
        return
    model, tokenizer = load_model(args.model)
    prompts = [
        "The capital of France is",
        "Write the numbers from one to ten: one, two,",
        "The pass key is 48152. Remember it. The weather was mild all week. What is the pass key? The pass key is",
        "Explain in one sentence why the sky is blue.",
    ]
    rows = check_against_reference(model, tokenizer, prompts, max_new_tokens=16)
    for row in rows:
        print(f"max logit diff {row['max_logit_diff']:.2e}  same tokens {row['same_tokens']}  | {row['prompt']}")
    ok = all(row["same_tokens"] and row["max_logit_diff"] < 1e-2 for row in rows)
    print("CHECK PASSED" if ok else "CHECK FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

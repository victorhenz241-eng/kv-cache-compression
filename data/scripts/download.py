"""Download WikiText-103 and save the experiment tasks for inspection.

Usage:
    python -m data.scripts.download                    # needs internet (Hugging Face)

Writes:
    data/raw/wikitext103_test.txt         the raw test split
    data/processed/wikitext_sentences.txt one clean sentence per line (real-text haystack, perplexity)
    data/processed/tasks_validation.jsonl and tasks_test.jsonl (same tasks the experiments generate)

Safe to run twice: the raw file is downloaded once, the rest is rebuilt.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

RAW = Path("data/raw/wikitext103_test.txt")
SENTENCES = Path("data/processed/wikitext_sentences.txt")
_HEADING = re.compile(r"^\s*=.*=\s*$")
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def clean_sentences(lines: list[str], min_chars: int = 40, max_chars: int = 300) -> list[str]:
    """Turn WikiText lines into tidy sentences: no headings, no very short or long ones.

    WikiText writes "@-@" for hyphens, "@,@" for thousands commas and puts
    spaces around punctuation; those are undone so the text reads naturally.
    """
    sentences = []
    for line in lines:
        if not line.strip() or _HEADING.match(line):
            continue
        text = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        text = re.sub(r"\s+([.,;:!?)'])", r"\1", text).replace("( ", "(").strip()
        sentences += [s for s in _SPLIT.split(text) if min_chars <= len(s) <= max_chars and "<unk>" not in s]
    return sentences


def download_wikitext() -> None:
    """Fetch the WikiText-103 test split once (about 1.3 MB of text)."""
    if RAW.exists():
        return
    from datasets import load_dataset

    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(
        "\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]),
        encoding="utf-8",
    )


def main() -> None:
    """Download, clean, and save tasks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    download_wikitext()
    sentences = clean_sentences(RAW.read_text(encoding="utf-8").splitlines())
    SENTENCES.parent.mkdir(parents=True, exist_ok=True)
    SENTENCES.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    print(f"{len(sentences)} WikiText sentences -> {SENTENCES}")

    from transformers import AutoTokenizer

    from src.preprocessing import save_tasks
    from src.training import ExperimentConfig

    config = ExperimentConfig.from_yaml(args.config)
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    for split, grid in (("validation", config.validation), ("test", config.test)):
        tasks = grid.build(split, tokenizer)
        save_tasks(tasks, Path(f"data/processed/tasks_{split}.jsonl"))
        print(f"{len(tasks)} {split} tasks -> data/processed/tasks_{split}.jsonl")


if __name__ == "__main__":
    main()

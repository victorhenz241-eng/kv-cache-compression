"""Shared fixtures: a tiny random Qwen2 model that needs no download."""

import pytest

from src.inference import tiny_random_model


@pytest.fixture(scope="session")
def tiny():
    """(model, tokenizer) with random weights; same every run."""
    return tiny_random_model()

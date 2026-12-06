"""Shared fixtures. The reference (Hugging Face) model is loaded once per test session."""
import pytest
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


@pytest.fixture(scope="session")
def hf_model():
    """Reference GPT-2 from Hugging Face: float32, eager attention (closest to our own maths)."""
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager")
    return model.float().eval()


@pytest.fixture(scope="session")
def tokenizer():
    return GPT2TokenizerFast.from_pretrained("gpt2")
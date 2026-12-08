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

@pytest.fixture(scope="session")
def ours(hf_model):
    """Our from-scratch GPT-2 with the reference weights copied in."""
    from rlab.models.gpt2 import GPT2
    from rlab.models.loading import load_gpt2_weights

    model = GPT2()
    load_gpt2_weights(model, hf_model.state_dict(), verbose=False)
    return model.eval()

from qwen_fixtures import hf_qwen, ours_qwen, tiny_tok  # noqa: E402,F401  (Stage 3 fixtures)

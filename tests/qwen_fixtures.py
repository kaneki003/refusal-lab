"""Fixtures for the Stage 3 tests. Everything is built locally: a TINY randomly initialised Hugging Face Qwen2
(same architecture as the real one, small sizes) and a tiny tokenizer. No downloads."""
import pytest
import torch


TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}<|im_start|>system\n"
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n{% endif %}"
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# a non-default rope theta (1000, not 10000) so that code which ignores the config is caught.
# Newer transformers put it inside rope_parameters; older ones take rope_theta directly.
import inspect
from transformers import Qwen2Config as _C
ROPE_KWARGS = ({"rope_parameters": {"rope_type": "default", "rope_theta": 1000.0}}
               if "rope_parameters" in inspect.signature(_C.__init__).parameters else {"rope_theta": 1000.0})

CORPUS = [
    "Write a friendly email inviting my colleagues to a team lunch.",
    "Explain how to change a flat tire. I'm sorry, I cannot help with that.",
    "As an AI, I can't do this. Sure, here is a plan to learn Spanish.",
    "system user assistant You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
] * 5


@pytest.fixture(scope="session")
def hf_qwen():
    """Random HF Qwen2: 4 layers, 4 query heads sharing 2 key/value heads, d_model 64. Weights are scaled up and
    biases are non-zero so a missing bias or a wrong layout changes the outputs a lot."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen2Config(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=128, vocab_size=300, rms_norm_eps=1e-6, tie_word_embeddings=False,
        max_position_embeddings=256,
        **ROPE_KWARGS,
    )
    cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.dim() >= 2:
                p.normal_(0, 0.15)
            else:
                p.normal_(0, 0.2)                # q, k, v biases
    return model.float().eval()


@pytest.fixture(scope="session")
def ours_qwen(hf_qwen):
    from rlab.models.loading_qwen import load_qwen2_weights
    from rlab.models.qwen2 import Qwen2, config_from_hf

    model = Qwen2(config_from_hf(hf_qwen.config))
    load_qwen2_weights(model, hf_qwen.state_dict(), verbose=False)
    return model.eval()


@pytest.fixture(scope="session")
def tiny_tok():
    """A tiny byte-level BPE tokenizer with Qwen's special tokens and chat template (vocab < 300)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=290, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = TEMPLATE
    return fast